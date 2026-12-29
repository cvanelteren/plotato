"""Wave 3 behavioral tests for bars, grouped/stacked bars, pie/stackplot, area/areax, and dist plots."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import plotato as plt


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


def test_bar_and_barh_stats_vector_props_errorbars_and_grouped_stacked() -> None:
    """bar/barh cover 2D stat reduction, vector RGBA colors, edge align, horizontal errorbars, and stacked hue."""
    fig, axs = plt.subplots(2, 2, figsize=(7.5, 5.5))

    # 1. bar with 2D statistical reduction (mean + std errorbars) and median + bar_labels fmt
    mat = np.array([[1.0, 2.0, 3.0], [1.5, 2.5, 3.5], [1.2, 2.8, 4.0]])
    axs[0].bar(mat, mean=True, barstd=True, facecolor="#2563eb", bar_labels="%.1f")
    axs[0].bar(mat, median=True, bars=False, edgecolor=(0.1, 0.1, 0.1, 1.0))

    # 2. Vector RGBA colors + NaN skip + align="edge" with array width + bar_labels
    axs[1].bar(
        [0.0, 1.0, 2.0],
        [2.0, np.nan, 4.0],
        width=[0.4, 0.4, 0.5],
        align="edge",
        color=[(0.1, 0.5, 0.9, 0.8), (0.9, 0.2, 0.2, 0.8), (0.2, 0.7, 0.3, 0.8)],
        bar_labels="%.0f",
    )
    # 1-arg DataFrame with string index
    df_bar = pd.DataFrame({"A": [2.0, 3.0], "B": [1.5, 2.5]}, index=["X", "Y"])
    axs[1].bar(df_bar, stacked=False)

    # 3. Stacked hue bars with positive AND negative values (vertical & horizontal)
    df_hue = pd.DataFrame(
        {
            "cat": ["G1", "G2", "G1", "G2"],
            "val": [3.0, -2.0, 1.5, -1.0],
            "grp": ["P", "P", "Q", "Q"],
        }
    )
    axs[2].bar("cat", "val", hue="grp", data=df_hue, stacked=True)
    axs[2].barh("cat", "val", hue="grp", data=df_hue, stacked=True)

    # 4. barh positional args (3 & 4 args), asymmetric xerr, facecolor, and duplicate arg TypeErrors
    axs[3].barh(
        [0, 1, 2],
        [2.0, 4.0, 3.0],
        0.5,
        [0.1, 0.2, 0.0],
        facecolor="#059669",
        xerr=np.array([[0.2, 0.3, 0.2], [0.4, 0.5, 0.3]]),
    )
    with pytest.raises(TypeError):
        axs[3].barh([0, 1], [1, 2], y=[0, 1])
    with pytest.raises(TypeError):
        axs[3].barh([0, 1], [1, 2], 0.5, height=0.5)
    with pytest.raises(TypeError):
        axs[3].barh([0, 1], [1, 2], 0.5, 0.0, 99)

    svg = fig.to_svg()
    assert svg.startswith("<svg") and "<rect" in svg


def test_pie_label_stackplot_area_areax_and_dist_hue() -> None:
    """pie_label, stackplot baselines, incremental stacked area/areax, and grouped boxplot/violinplot work."""
    fig, axs = plt.subplots(2, 2, figsize=(7.5, 5.5))

    # 1. pie + pie_label (clearing _last_pie_meta to exercise JSON spec recovery, callable fmt, labels seq)
    s_pie = pd.Series([30.0, 50.0, 20.0], index=["Alpha", "Beta", "Gamma"])
    axs[0].pie(s_pie)
    axs[0]._last_pie_meta = None
    axs[0].pie_label(labels=lambda pct: f"{pct:.0f}%")
    axs[0].pie_label(labels=["A", "B", "C"])
    with pytest.raises(ValueError):
        axs[0].pie_label(values=[])

    # 2. stackplot: 2D array, wiggle baseline, length mismatch & unknown baseline errors
    x = np.linspace(0.0, 4.0, 6)
    y2d = np.array([[1.0, 2.0, 1.5, 2.5, 2.0, 1.0], [0.5, 1.0, 1.5, 1.0, 0.5, 1.0]])
    axs[1].stackplot(x, y2d, baseline="wiggle", labels=["L1", "L2"])
    with pytest.raises(ValueError):
        axs[1].stackplot(x)
    with pytest.raises(ValueError):
        axs[1].stackplot(x[:3], y2d)
    with pytest.raises(ValueError, match="Unknown stackplot baseline"):
        axs[1].stackplot(x, y2d, baseline="unknown_base")

    # 3. area & areax: empty input, where mask, incremental stacked=True, multi-series areax
    assert axs[2].area([], []) is axs[2]
    axs[2].area(x, [1.0, 1.5, 2.0, 1.5, 1.0, 0.5], stacked=True, label="S1")
    axs[2].area(x, [0.5, 0.8, 0.6, 0.9, 0.7, 0.4], stacked=True, label="S2")
    axs[2].area(x, [0.2, 0.4, 0.6, 0.4, 0.2, 0.1], where=x > 1.0)
    # fill_between with NaN forces non-fast path cleanly
    axs[2].fill_between([0.0, 1.0, np.nan, 3.0, 4.0], [0.0, 1.0, np.nan, 1.0, 0.0], 0.0)

    fig_ax, ax_ax = plt.subplots()
    assert ax_ax.areax([], []) is ax_ax
    ax_ax.areax(x, [1.0, 1.2, 1.4, 1.2, 1.0, 0.8], stacked=True, label="AX1")
    ax_ax.areax(x, [0.4, 0.5, 0.6, 0.5, 0.4, 0.3], stacked=True, label="AX2")
    ax_ax.areax(x, np.column_stack([np.ones(6), np.full(6, 0.5)]), where=x >= 0.0)
    assert ax_ax.figure.to_svg().startswith("<svg")

    # 4. Grouped boxplot & violinplot with hue (vertical and horizontal) + missing x error
    rng = np.random.default_rng(7)
    df_dist = pd.DataFrame(
        {
            "cat": ["C1"] * 12 + ["C2"] * 12,
            "val": rng.normal(size=24),
            "hue": (["H1"] * 6 + ["H2"] * 6) * 2,
        }
    )
    axs[3].boxplot(
        x="cat", y="val", hue="hue", data=df_dist, cycle=["#2563eb", "#dc2626"]
    )
    fig_vh, ax_vh = plt.subplots()
    ax_vh.violinplot(x="cat", y="val", hue="hue", data=df_dist, vert=False)
    ax_vh.boxplot(y="val", hue="hue", data=df_dist)

    svg = fig.to_svg()
    assert svg.startswith("<svg") and "Alpha" in svg or "L1" in svg
    assert fig_vh.to_svg().startswith("<svg")
