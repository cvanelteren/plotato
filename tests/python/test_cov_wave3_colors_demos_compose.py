"""Wave 3 behavioral tests for _demos_swatches, _colors_cmap, _colors_cycle, and compose."""

from __future__ import annotations

import numpy as np
import pytest

import plotato as plt
from plotato._colors_cmap import Colormap
from plotato._colors_cycle import Cycle, get_colors
from plotato._demos_swatches import (
    _resolve_cmap_for_channels,
    _resolve_cycle_obj,
    _sample_rust_colormap_rgb,
    show_cmaps,
    show_cycles,
)
from plotato.compose import ComposeGroup, Spacer, compose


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


def test_colors_cmap_and_cycle_advanced_construction_and_slicing() -> None:
    """Colormap and Cycle handle single-color, matplotlib fallback, cut/shift/alpha, and mixed sampling."""
    # Single-color perceptual colormap + cut + shift + alpha + reversed + shifted 180
    cm_mono = Colormap("#2563eb", cut=0.1, shift=30.0, alpha=0.85, discrete=6)
    assert len(cm_mono.colors(6)) == 6

    cm_sh = Colormap("twilight_s", reverse=True)
    assert cm_sh.cyclic is True
    assert cm_sh.sample(0.25).startswith("#")

    # Matplotlib-only colormap fallback (e.g. 'gnuplot2')
    cm_mpl = Colormap("gnuplot2")
    assert cm_mpl.base_name == "gnuplot2"
    assert cm_mpl.sample(0.5).startswith("#")

    # Cycle with Colormap objects, samples, reverse, kw colors, and dict-iterable extraction
    cyc_cm = Cycle(Colormap("viridis"), samples=5, reverse=True)
    assert len(cyc_cm.to_list()) == 5
    assert "Cycle(" in repr(cyc_cm)

    cyc_multi = Cycle(Colormap("viridis"), Colormap("plasma"), samples=4)
    assert len(cyc_multi.to_list()) == 4

    cyc_fracs = Cycle("viridis", samples=[0.1, 0.5, 0.9])
    assert len(cyc_fracs.to_list()) == 3

    cyc_kw = Cycle(colors=["#ef4444", "#2563eb", "#16a34a"])
    assert len(cyc_kw.to_list()) == 3

    # get_colors with Colormap, Cycle name, and list
    cols_cm = get_colors(Colormap("plasma"), samples=4, left=0.1, right=0.9)
    assert len(cols_cm) == 4
    cols_cyc = get_colors("okabe_ito", samples=3)
    assert len(cols_cyc) == 3
    cols_list = get_colors(["#111111", "#222222", "#333333"], samples=2)
    assert len(cols_list) == 2


def test_demos_swatches_rust_lut_sampling_custom_cmaps_and_cycles() -> None:
    """_demos_swatches samples Rust built-in LUTs, custom cmaps/cycles, and renders swatch galleries."""
    lut = _sample_rust_colormap_rgb("viridis")
    assert lut.shape == (256, 3) and 0.0 <= lut.min() <= lut.max() <= 1.0
    # Cached hit returns independent copy
    lut2 = _sample_rust_colormap_rgb("viridis")
    np.testing.assert_allclose(lut, lut2)

    # _resolve_cmap_for_channels with n != 256 resampling
    name_r, _, rgbs_16 = _resolve_cmap_for_channels("viridis", n=16)
    assert name_r.lower() == "viridis" and rgbs_16.shape == (16, 3)

    # _resolve_cycle_obj raises on completely unknown cycle
    with pytest.raises(ValueError):
        _resolve_cycle_obj("totally_nonexistent_cycle_xyz")

    # show_cmaps with custom registered colormap, include_all, and explicit args
    cm_user = Colormap(["#0f172a", "#38bdf8", "#f8fafc"], name="wave3_custom_test_cm")
    fig_cm, _axs_cm = show_cmaps("viridis", cm_user, include_all=False, refwidth=2.5)
    svg_cm = fig_cm.to_svg()
    assert "viridis" in svg_cm.lower() and "wave3_custom_test_cm" in svg_cm

    # show_cycles with filter + empty filter ValueError
    fig_cy, _axs_cy = show_cycles("okabe_ito", refwidth=2.5)
    assert fig_cy.to_svg().startswith("<svg")
    with pytest.raises(ValueError, match="No color cycles matched"):
        show_cycles(include="zzzz_nonexistent_cycle_filter")


def test_compose_operators_spacers_transforms_and_grid_composition() -> None:
    """compose supports Spacer/ComposeGroup | and / operators, nested sequences, and transformed artists."""
    f1, ax1 = plt.subplots(figsize=(3.0, 2.2))
    ax1.plot([0.0, 1.0, 2.0], [1.0, 2.0, 1.5], label="L1")
    ax1.text(0.5, 0.9, "AxesLabel", transform=ax1.transAxes)
    ax1.text(1.0, 0.5, "XAxisLabel", transform=ax1.get_xaxis_transform())
    ax1.text(0.5, 1.5, "YAxisLabel", transform=ax1.get_yaxis_transform())
    ax1.legend(loc="ul")

    f2, ax2 = plt.subplots(figsize=(3.0, 2.2))
    ax2.plot([0.0, 1.0, 2.0], [2.0, 1.0, 2.5], label="L2")
    ax2.legend(loc="ur")

    # Spacer operators with Figure, ComposeGroup, Spacer, and None
    sp = Spacer()
    grp_h = sp | f1
    assert isinstance(grp_h, plt.Figure)
    grp_sp_none = None | sp
    assert isinstance(grp_sp_none, ComposeGroup) and grp_sp_none._has_figure() is False
    grp_v = sp / f2
    assert isinstance(grp_v, plt.Figure)
    grp_v2 = None / sp
    assert isinstance(grp_v2, ComposeGroup)
    grp_nested = (sp | grp_sp_none) / (f2 | sp)
    assert isinstance(grp_nested, plt.Figure)

    # Render composed figure via operators and via compose() with width/height ratios
    out_fig = compose([f1, f2], width_ratios=[1.0, 1.5])
    svg1 = out_fig.to_svg()
    assert "AxesLabel" in svg1 and "L1" in svg1 and "L2" in svg1

    out_v = compose([[f1], [f2]], height_ratios=[1.0, 2.0])
    svg2 = out_v.to_svg()
    assert svg2.startswith("<svg") and "L1" in svg2 and "L2" in svg2

    # Single-row list composition and empty sequence ValueError
    out_row = compose([[f1, f2]])
    assert out_row.to_svg().startswith("<svg")
    with pytest.raises(ValueError):
        compose([])
