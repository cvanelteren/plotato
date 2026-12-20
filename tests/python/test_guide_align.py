"""Tests for outer colorbar & legend parallel alignment (`align=`)."""

import json
import numpy as np
import pytest

import megaplot as mp


def test_axes_and_figure_colorbar_align_variants():
    fig, axs = mp.subplots(ncols=2)
    z = np.arange(16, dtype=float).reshape(4, 4)
    m0 = axs[0].pcolormesh(z)
    m1 = axs[1].pcolormesh(z)

    axs[0].colorbar(m0, loc="right", shrink=0.5, align="top", label="top")
    axs[0].colorbar(m0, loc="right", shrink=0.5, align="bottom", label="bottom")
    axs[1].colorbar(m1, loc="top", shrink=0.5, align="left", label="left")
    axs[1].colorbar(m1, loc="bottom", shrink=0.5, align="right", label="right")
    fig.colorbar(m0, loc="left", shrink=0.6, align="t")
    fig.colorbar(m1, loc="bottom", shrink=0.6, align="r")

    spec = json.loads(fig.to_json())
    cb_aligns = [g["Colorbar"]["align"] for g in spec["guides"] if "Colorbar" in g]
    assert cb_aligns == ["Start", "End", "Start", "End", "Start", "End"]

    svg = fig.to_svg()
    assert svg.startswith("<svg")
    png = fig.to_png()
    assert png.startswith(b"\x89PNG")


def test_outer_legend_align_and_validation():
    fig, ax = mp.subplots()
    ax.plot([0, 1], [0, 1], label="A")
    ax.plot([0, 1], [1, 0], label="B")

    ax.legend(loc="bottom", align="right", ncol=2)
    ax.legend(loc="left", align="bottom", ncol=1)
    fig.legend(loc="top", align="left", ncol=2)
    fig.legend(loc="right", align="top", ncol=1)

    spec = json.loads(fig.to_json())
    leg_aligns = [g["Legend"]["align"] for g in spec["guides"] if "Legend" in g]
    assert leg_aligns == ["End", "End", "Start", "Start"]

    with pytest.raises(ValueError, match="horizontal"):
        ax.colorbar("magma", loc="right", align="left")

    with pytest.raises(ValueError, match="vertical"):
        ax.colorbar("magma", loc="top", align="bottom")

    with pytest.raises(ValueError, match="horizontal"):
        ax.legend(loc="left", align="right")
