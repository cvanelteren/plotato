"""Wave 2 behavioral coverage tests for axes legend/colorbar guides and colorbar proxies."""

from __future__ import annotations

import json
from collections.abc import Iterator

import matplotlib.lines as mlines
import numpy as np
import pytest

import plotato as plt
from plotato.colors import Colormap
from plotato.scales import DiscreteNorm, LogNorm


class _SimpleLoc:
    def tick_values(self, vmin: float, vmax: float) -> list[float]:
        return [vmin, 0.5 * (vmin + vmax), vmax]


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


def test_axes_legend_positional_shorthands_handle_kw_bbox_and_helpers() -> None:
    fig, axs = plt.subplots(ncols=2, refwidth=3.0)
    ax0, ax1 = axs[0], axs[1]
    x = np.linspace(0.0, 5.0, 30)
    l1 = ax0.plot(x, np.sin(x), color="#2563eb", label="Sin")
    l2 = ax0.plot(x, np.cos(x), color="#dc2626", label="Cos")

    # Positional shorthands: (loc,), (handle,), ([handles],), ([labels],), (handles, labels)
    ax0.legend("ul")
    ax0.legend(l1[0])
    ax0.legend([l1[0], l2[0]])
    ax0.legend(["Custom A", "Custom B"])
    ax0.legend(
        [l1[0], l2[0]],
        ["Wave 1", "Wave 2"],
        loc="b",
        handle_kw={
            "marker": "d",
            "markersize": 5.0,
            "linewidth": 2.0,
            "linestyle": "--",
            "alpha": 0.8,
        },
    )
    assert ax0._last_legend_entries is not None
    assert ax0._last_legend_entries[0]["marker"] == "d"
    assert ax0._last_legend_entries[0]["linewidth"] == pytest.approx(2.0)

    # Too many positional args
    with pytest.raises(TypeError, match="at most 2"):
        ax0.legend("ul", ["a"], ["extra"])

    # Invalid spacing unit string raises ValueError
    with pytest.raises(ValueError):
        ax0.legend(columnspacing="15notunit")

    # Invalid bbox_to_anchor length / type
    with pytest.raises(ValueError, match="2-tuple or 4-tuple"):
        ax0.legend(bbox_to_anchor=(0.1, 0.2, 0.3))  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="2-tuple or 4-tuple"):
        ax0.legend(bbox_to_anchor="invalid")  # type: ignore[arg-type]

    # Valid 2-tuple & 4-tuple bbox_to_anchor + label_color alias + fc/ec + unit spacings
    ax0.legend(
        loc="ur",
        bbox_to_anchor=(0.95, 0.95, 0.2, 0.2),
        fc="#f8fafc",
        ec="#94a3b8",
        framealpha=0.9,
        fancybox=True,
        shadow=True,
        columnspacing="1.5em",
        pad="4pt",
        label_color="#0f172a",
    )

    # Materialize entries from Rust spec when handle_kw is given without explicit handles/labels
    ax1.plot(x, np.exp(-0.3 * x), color="#0f766e", label="Decay")
    ax1.legend(loc="ur", handle_kw={"marker": "s", "ms": 4.0, "lw": 1.8, "ls": ":"})
    assert ax1._last_legend_entries is not None
    assert ax1._last_legend_entries[0]["label"] == "Decay"
    assert ax1._last_legend_entries[0]["marker"] == "s"

    # External Matplotlib proxy artist via add_artist() picked up automatically by legend()
    fig_ext, ax_ext = plt.subplots(refwidth=2.8)
    ax_ext.plot(x, x)
    ext_line = mlines.Line2D([], [], color="#9333ea", label="ExternalProxy")
    ax_ext.add_artist(ext_line)
    ax_ext.legend(loc="ul")
    assert "ExternalProxy" in fig_ext.to_svg()

    # Specialized legend methods on Axes: entrylegend, catlegend, numlegend, sizelegend, geolegend
    fig_sp, axs_sp = plt.subplots(nrows=2, ncols=3, refwidth=2.4)
    axs_sp[0, 0].plot(x, np.sin(x))
    axs_sp[0, 0].entrylegend(
        [
            plt.LegendEntry("E1", color="#2563eb"),
            plt.LegendEntry("E2", color="#dc2626"),
        ],
        loc="ur",
    )
    axs_sp[0, 1].scatter(x[:10], np.sin(x[:10]))
    axs_sp[0, 1].catlegend(["CatA", "CatB"], colors=["#16a34a", "#f59e0b"], loc="ur")
    axs_sp[0, 2].plot(x, np.cos(x))
    axs_sp[0, 2].numlegend([1.0, 5.0, 10.0], cmap="viridis", title="Level")
    axs_sp[1, 0].scatter(x[:10], x[:10], s=np.linspace(10.0, 60.0, 10))
    axs_sp[1, 0].sizelegend([10.0, 35.0, 60.0], title="Size")
    axs_sp[1, 1].plot(x, x)
    axs_sp[1, 1].geolegend(["Wet", "Dry"], colors=["#0284c7", "#d97706"], loc="ll")
    svg_sp = fig_sp.to_svg()
    assert (
        "CatA" in svg_sp and "Level" in svg_sp and "Size" in svg_sp and "Wet" in svg_sp
    )


def test_axes_colorbar_variants_minorticks_values_and_proxies() -> None:
    fig, axs = plt.subplots(nrows=2, ncols=2, refwidth=2.8)
    z = np.arange(16, dtype=np.float64).reshape(4, 4) + 1.0

    # Validation error on invalid extend
    with pytest.raises(ValueError, match="extend"):
        axs[0, 0].colorbar(cmap="viridis", extend="bogus")

    # Colorbar from color list, empty list, artist handle list, single _ArtistHandle, Colormap
    m0 = axs[0, 0].imshow(z, cmap="viridis")
    cb0 = axs[0, 0].colorbar(
        ["#2563eb", "#10b981", "#f59e0b", "#ef4444"],
        loc="r",
        values=["Q1", "Q2", "Q3", "Q4"],
        minorticks=0.5,
        extend="both",
        extendfrac=0.05,
        extendrect=True,
        drawedges=True,
        reverse=True,
        tickloc="right",
        ticklen="4pt",
        tickdir="in",
        labelsize=9.0,
        ticklabelsize=8.0,
        labelweight="bold",
        labelrotation=90.0,
        label="Quartiles",
    )
    assert hasattr(axs[0, 0], "_minorlocator")

    # Colorbar from sequence of _ArtistHandles, scalar ticks step, custom locator, center_levels
    hs = [
        axs[0, 1].plot([0.0, 1.0], [i, i + 1], color=c)[0]
        for i, c in enumerate(["#1d4ed8", "#16a34a", "#dc2626"])
    ]
    cb1 = axs[0, 1].colorbar(
        hs,
        loc="r",
        values=[10.0, 20.0, 30.0],
        center_levels=True,
        minorticks=[12.0, 18.0, 25.0],
        label="Series",
    )
    assert hasattr(axs[0, 1], "_minorlocator")
    assert len(axs[0, 1]._minorlocator.tick_values(0.0, 30.0)) == 3

    # Discrete colorbar with LogNorm inner + custom locator + scalar tick step + inset
    m2 = axs[1, 0].imshow(z, cmap="plasma", norm=LogNorm(vmin=1.0, vmax=16.0))
    cb2 = axs[1, 0].colorbar(
        m2,
        loc="ur",
        discrete=True,
        levels=4,
        locator=_SimpleLoc(),
        frame=True,
        framealpha=0.85,
        length=0.5,
        minorticks=_SimpleLoc(),
        label="LogZ",
    )
    assert cb2 is not None

    # Colorbar from single _ArtistHandle and empty list fallback + scalar step ticks
    h_single = axs[1, 1].plot([0.0, 2.0], [0.0, 4.0], color="#7c3aed")[0]
    axs[1, 1].colorbar(
        [],
        loc="b",
        cmap=Colormap("viridis"),
        vmin=0.0,
        vmax=10.0,
        ticks=2.5,
        labels=["0", "2.5", "5", "7.5", "10"],
    )
    cb3 = axs[1, 1].colorbar(
        h_single, loc="r", vmin=0.0, vmax=4.0, ticks=1.0, format="%.1f"
    )

    # Exercise _ColorbarProxy, _ColorbarAxesProxy, and _ColorbarOutlineProxy thoroughly
    cb0.outline.set_linewidth(1.5)
    cb0.outline.set_edgecolor("#1e293b")
    cb0.outline.set_visible(True)
    assert cb0.outline._linewidth == pytest.approx(1.5)
    assert cb0.outline._edgecolor == "#1e293b"
    assert cb0.outline._visible is True

    cb3.set_label("Updated Label", fontsize=10.0)
    cb3.set_ticks([0.0, 2.0, 4.0], labels=["Lo", "Mid", "Hi"])
    cb3.set_ticklabels(["Low", "Medium", "High"], fontsize=8.5)
    cb3.minorticks_on()
    cb3.minorticks_off()
    assert cb3.update_normal(m0) is None

    # cb.ax proxy methods
    cb3.ax.tick_params(which="minor", length=2.0, labelsize=8.0)
    cb3.ax.tick_params(which="minor", length=0.0)
    cb3.ax.set_yticks([0.0, 2.0, 4.0], labels=["A", "B", "C"])
    cb3.ax.set_xticks([0.0, 2.0, 4.0])
    cb3.ax.set_yticklabels(["A1", "B1", "C1"])
    cb3.ax.set_xticklabels(["X1", "X2", "X3"])
    cb3.ax.minorticks_on()
    cb3.ax.minorticks_off()
    cb3.ax.set_ylabel("YLab", fontsize=9.0)
    cb3.ax.set_xlabel("XLab", fontsize=9.0)
    cb3.ax.format(
        label="FmtLab",
        ticks=[0.0, 2.0, 4.0],
        ticklabels=["0", "2", "4"],
        labelsize=9.5,
        ticklabelsize=8.0,
        minorticks=True,
    )
    # Forwarding to host_ax via __getattr__
    assert cb3.ax.get_xlim() is not None
    # Forwarding to fallback via __getattr__
    assert cb1.get_xlim() is not None

    # Queued colorbar proxy updates before flush (exercises _slot_ref branch in _update)
    fig_q, ax_q = plt.subplots(refwidth=2.8)
    ax_q.imshow(z, cmap="viridis")
    cb_q = ax_q.colorbar(loc="r", queue=True, vmin=1.0, vmax=16.0)
    cb_q.set_label("QueuedCB", fontsize=10.0)
    cb_q.set_ticks([1.0, 8.0, 16.0], labels=["Min", "Mid", "Max"])
    cb_q.minorticks_on()
    cb_q.ax.tick_params(labelsize=8.5)
    svg_q = fig_q.to_svg()
    assert "QueuedCB" in svg_q and "Mid" in svg_q

    # Verify DiscreteNorm with inner norm on colorbar
    fig_dn, ax_dn = plt.subplots(refwidth=2.6)
    m_dn = ax_dn.imshow(
        z,
        cmap="viridis",
        norm=DiscreteNorm([1.0, 4.0, 8.0, 16.0], norm=LogNorm(1.0, 16.0)),
    )
    ax_dn.colorbar(m_dn, loc="r", discrete=True)
    spec_dn = json.loads(fig_dn._handle.to_json())
    assert len(spec_dn["guides"]) >= 1
    assert "Quartiles" in fig.to_svg()
