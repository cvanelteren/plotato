"""Wave 3 long-tail behavioral tests for ternary, fancy arrows, coords, 3D, PSD, and density grammar."""

from __future__ import annotations

import math
import types

import numpy as np
import pandas as pd
import pytest

import plotato as plt
from plotato._annotate_helpers_coords import (
    _coord_spec_for_axis,
    _data_to_axes_frac,
    _frac_to_data_coord,
    _get_layout_metrics_pt,
    resolve_coord,
)
from plotato._extra_primitives_psd import _build_window
from plotato._patches_draw_arrow import _fallback_cartesian_state
from plotato._patches_scale_bridge import (
    _collect_live_figure_axes,
    _extract_cartesian_transform_state,
    _scale_forward_scalar,
    _scale_inverse_scalar,
)
from plotato import aes, facet_grid, facet_wrap, geom_density, geom_histogram, ggplot
from plotato.patches import FancyArrowPatch
from plotato.ternary import barycentric_to_cartesian, init_ternary_axes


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


def test_ternary_init_axes_grid_ticks_and_barycentric_normalization() -> None:
    """Verify non-unit barycentric normalization and full ternary axes decoration."""
    xs, ys = barycentric_to_cartesian([20.0, 0.0], [30.0, 0.0], [50.0, 0.0])
    assert xs.shape == (2,) and ys.shape == (2,)
    assert np.isfinite(xs).all() and np.isfinite(ys).all()
    assert xs[0] == pytest.approx(0.6, abs=1e-6)

    fig, ax = plt.subplots()
    ret = init_ternary_axes(
        ax,
        scale=100.0,
        nticks=4,
        grid=True,
        show_ticks=True,
        tlabel="SiO2",
        llabel="Al2O3",
        rlabel="FeO",
    )
    assert ret is ax
    svg = fig.to_svg()
    assert "SiO2" in svg and "Al2O3" in svg and "FeO" in svg
    assert "25" in svg and "50" in svg and "75" in svg


def test_fancy_arrows_scale_bridge_and_annotate_coords() -> None:
    """Verify FancyArrowPatch head modes, shrink clamping, scale edge cases, and coord helpers."""
    fig, ax = plt.subplots()
    ax.plot([0.0, 10.0], [0.0, 10.0])
    ax.invert_yaxis()

    # Reverse arrow (<-), double-headed (<->), curved with huge shrink, axes transform, invisible, zero-len, no-ls
    p_rev = FancyArrowPatch(
        (1.0, 2.0), (8.0, 7.0), arrowstyle="<-", edgecolor="none", facecolor="#cc3300"
    )
    p_dbl = FancyArrowPatch(
        (2.0, 8.0),
        (9.0, 3.0),
        arrowstyle="<->",
        connectionstyle="arc3,rad=0.25",
        shrinkA=500,
        shrinkB=500,
    )
    p_str_shrink = FancyArrowPatch(
        (1.0, 1.0), (5.0, 5.0), arrowstyle="->", shrinkA=500, shrinkB=500
    )
    p_ax_tf = FancyArrowPatch(
        (0.1, 0.2), (0.8, 0.7), arrowstyle="<->", transform=ax.transAxes
    )
    p_ax_rev = FancyArrowPatch(
        (0.2, 0.8), (0.7, 0.2), arrowstyle="<-", transform=ax.transAxes
    )
    p_inv = FancyArrowPatch((1.0, 1.0), (4.0, 4.0), arrowstyle="->", visible=False)
    p_zero = FancyArrowPatch((3.0, 3.0), (3.0, 3.0), arrowstyle="->")
    p_zero_tf = FancyArrowPatch(
        (0.5, 0.5), (0.5, 0.5), arrowstyle="->", transform=ax.transAxes
    )
    p_none_ls = FancyArrowPatch(
        (1.0, 4.0), (6.0, 4.0), arrowstyle="->", linestyle="none", linewidth=0.0
    )
    for p in (
        p_rev,
        p_dbl,
        p_str_shrink,
        p_ax_tf,
        p_ax_rev,
        p_inv,
        p_zero,
        p_zero_tf,
        p_none_ls,
    ):
        ax.add_patch(p)
    svg = fig.to_svg()
    assert "#cc3300" in svg and "<path" in svg

    # Degenerate fallback cartesian state (equal points, broken figure size)
    dummy_ax = types.SimpleNamespace(
        _figure=types.SimpleNamespace(
            get_size_inches=lambda: (_ for _ in ()).throw(ValueError("bad"))
        )
    )
    fb = _fallback_cartesian_state(dummy_ax, (2.0, 2.0), (2.0, 2.0))
    assert fb["x0"] == 0.0 and fb["x1"] == 1.0 and fb["y0"] == 0.0 and fb["y1"] == 1.0

    # Scale bridge invalid/unknown config fallbacks
    symlog_bad = {"SymLog": {"linthresh": 1.0, "linscale": 0.0, "base": 0.5}}
    assert math.isfinite(_scale_forward_scalar(5.0, symlog_bad))
    assert math.isfinite(_scale_inverse_scalar(2.0, symlog_bad))
    pow_bad = {"Power": {"gamma": -1.0}}
    assert _scale_forward_scalar(3.0, pow_bad) == pytest.approx(3.0)
    assert _scale_inverse_scalar(3.0, pow_bad) == pytest.approx(3.0)
    assert _scale_forward_scalar(2.5, "UnknownScale") == pytest.approx(2.5)
    assert _scale_inverse_scalar(2.5, "UnknownScale") == pytest.approx(2.5)

    # _extract_cartesian_transform_state edge cases
    assert _extract_cartesian_transform_state({}, {}, 999) is None
    assert (
        _extract_cartesian_transform_state(
            {"axes": [{"id": 0, "projection": "Polar"}]}, {}, 0
        )
        is None
    )
    assert (
        _extract_cartesian_transform_state(
            {"axes": [{"id": 0, "projection": "Cartesian2D"}]}, {"axes": []}, 0
        )
        is None
    )
    assert _collect_live_figure_axes(None) == []

    # Annotate coordinate helpers
    fake_fig = types.SimpleNamespace(dpi=120.0, get_size_inches=lambda: (4.0, 3.0))
    fake_ax = types.SimpleNamespace(_figure=fake_fig, _handle=None, _id=0)
    _, _, _, _, w_pt, h_pt, dpi = _get_layout_metrics_pt(fake_ax)
    assert (
        w_pt == pytest.approx(288.0)
        and h_pt == pytest.approx(216.0)
        and dpi == pytest.approx(120.0)
    )

    fake_handle = types.SimpleNamespace(
        spec_meta_json=lambda: '{"size_in": [5.0, 2.5], "dpi": 150.0}'
    )
    fake_ax2 = types.SimpleNamespace(_figure=None, _handle=fake_handle, _id=0)
    _, _, _, _, w2, h2, d2 = _get_layout_metrics_pt(fake_ax2)
    assert (
        w2 == pytest.approx(360.0)
        and h2 == pytest.approx(180.0)
        and d2 == pytest.approx(150.0)
    )

    assert _frac_to_data_coord(0.5, 0.0, 10.0, "Linear", False) == pytest.approx(5.0)
    assert _data_to_axes_frac(5.0, 0.0, 10.0, "Linear", False) == pytest.approx(0.5)
    with pytest.raises(ValueError, match="Unsupported coordinate system"):
        _coord_spec_for_axis("bogus_coords", ax, "x")

    # resolve_coord with custom object exposing transform()
    custom_tf = types.SimpleNamespace(transform=lambda pt: ax.transData.transform(pt))
    rx, ry = resolve_coord(ax, (3.0, 4.0), custom_tf)
    assert rx == pytest.approx(3.0, abs=0.2) and ry == pytest.approx(4.0, abs=0.2)


def test_plot3d_bar3d_and_quiver3d_color_and_bounds_branches() -> None:
    """Verify bar3d/quiver3d NaN guards, color modes, constant cmap norm, and negative deltas."""
    fig, ax = plt.subplots(proj="3d")
    # All-NaN early returns
    assert ax.bar3d([np.nan], [np.nan], [np.nan], [1.0], [1.0], [1.0]) is ax
    assert ax.quiver3d([np.nan], [0.0], [0.0], [1.0], [0.0], [0.0]) is ax

    # bar3d with color=None, constant cmap values, per-bar float color array, RGB matrix, empty list, sequence, negative dx/dy/dz
    ax.bar3d(
        [0.0, 1.0],
        [0.0, 1.0],
        [0.0, 0.0],
        [-0.4, 0.4],
        [-0.4, 0.4],
        [-1.0, 2.0],
        color=None,
    )
    ax.bar3d(
        [2.0, 3.0],
        [0.0, 1.0],
        [0.0, 0.0],
        [0.5, 0.5],
        [0.5, 0.5],
        [1.0, 1.0],
        cmap="viridis",
        color=[5.0, 5.0],
    )
    ax.bar3d(
        [4.0, 5.0],
        [0.0, 1.0],
        [0.0, 0.0],
        [0.5, 0.5],
        [0.5, 0.5],
        [1.0, 2.0],
        color=np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]),
    )
    ax.bar3d([6.0], [0.0], [0.0], [0.5], [0.5], [1.0], color=[])
    ax.bar3d(
        [7.0, 8.0],
        [0.0, 1.0],
        [0.0, 0.0],
        [0.5, 0.5],
        [0.5, 0.5],
        [1.0, 2.0],
        color=["#aa2200", "#0066aa"],
    )

    # quiver3d with empty color sequence and zero-magnitude vector
    ax.quiver3d(
        [0.0, 1.0], [0.0, 1.0], [0.0, 1.0], [0.0, 1.0], [0.0, 0.5], [0.0, 0.2], color=[]
    )
    svg = fig.to_svg()
    assert "<polygon" in svg or "<path" in svg


def test_extra_primitives_psd_csd_and_specgram_modes() -> None:
    """Verify window builder, Welch PSD/CSD padding & scaling, and all specgram modes."""
    assert _build_window(1, None).tolist() == [1.0]
    w_fn = _build_window(8, lambda n: np.ones(n))
    assert w_fn.tolist() == [1.0] * 8
    w_arr = _build_window(8, np.ones(8))
    assert w_arr.size == 8
    with pytest.raises(ValueError, match="Window length"):
        _build_window(8, np.ones(4))

    rng = np.random.default_rng(11)
    sig_short = rng.normal(size=10)
    sig_long = np.sin(
        2.0 * np.pi * 5.0 * np.linspace(0.0, 1.0, 128)
    ) + 0.1 * rng.normal(size=128)

    fig, axs = plt.subplots(nrows=2, ncols=3)
    with pytest.raises(ValueError, match="non-empty"):
        axs[0, 0].psd([])
    # Short signal padded, odd NFFT, scale_by_freq=False, zero-sum window fallback
    res_psd1 = axs[0, 0].psd(
        sig_short, NFFT=15, Fs=64.0, scale_by_freq=False, window=np.ones(15)
    )
    res_psd2 = axs[0, 0].psd(
        sig_short, NFFT=15, Fs=64.0, scale_by_freq=True, window=np.zeros(15)
    )
    assert res_psd1 is not None and res_psd2 is not None

    # specgram validation and all modes: magnitude, angle, phase, linear scale, short signal
    with pytest.raises(ValueError, match="non-empty"):
        axs[0, 1].specgram([])
    with pytest.raises(ValueError, match="Unknown specgram mode"):
        axs[0, 1].specgram(sig_long, mode="bogus")

    s_mag = axs[0, 1].specgram(
        sig_short, NFFT=15, noverlap=4, mode="magnitude", scale="linear"
    )
    s_ang = axs[0, 2].specgram(
        sig_long, NFFT=32, noverlap=8, mode="angle", scale="linear"
    )
    s_pha = axs[1, 0].specgram(
        sig_long, NFFT=32, noverlap=8, mode="phase", scale="linear"
    )
    s_psd = axs[1, 1].specgram(sig_long, NFFT=31, noverlap=8, mode="psd", scale="dB")
    assert (
        s_mag is not None
        and s_ang is not None
        and s_pha is not None
        and s_psd is not None
    )
    assert "<svg" in fig.to_svg() and (
        "<image" in fig.to_svg() or "<rect" in fig.to_svg()
    )


def test_grammar_plus_density_facet_grid_wrap_group_and_overlay() -> None:
    """Verify density-only and overlaid histogram+density grammar with facet_grid, facet_wrap, and NaNs."""
    rng = np.random.default_rng(42)
    df = pd.DataFrame(
        {
            "val": np.concatenate(
                [rng.normal(0.0, 1.0, 25), [np.nan, np.inf], rng.normal(2.0, 0.8, 25)]
            ),
            "grp": (["A", "B"] * 25) + [None, "A"],
            "sub": (["s1", "s2"] * 26),
            "row": (["R1"] * 26) + (["R2"] * 26),
            "col": (["C1", "C2"] * 25) + [None, "C2"],
        }
    )

    # Validation errors on density-only grammar
    with pytest.raises(ValueError, match="requires an `x`"):
        (ggplot(df, aes()) + geom_density()).build()
    with pytest.raises(KeyError, match="missing_col"):
        (ggplot(df, aes(x="missing_col")) + geom_density()).build()

    # Density-only with facet_grid + color + group + NaN/None filtering
    fig_grid = (
        ggplot(df, aes(x="val", color="grp", group="sub"))
        + geom_density()
        + facet_grid(rows="row", cols="col")
    ).build()
    svg_grid = fig_grid.to_svg()
    assert "R1" in svg_grid and "C1" in svg_grid and "<path" in svg_grid

    # Overlaid histogram + density with facet_wrap and facet_grid
    fig_wrap = (
        ggplot(df, aes(x="val", color="grp"))
        + geom_histogram(bins=8)
        + geom_density()
        + facet_wrap("row")
    ).build()
    assert "R1" in fig_wrap.to_svg() and "R2" in fig_wrap.to_svg()

    fig_ov_grid = (
        ggplot(df, aes(x="val", color="grp"))
        + geom_histogram(bins=8)
        + geom_density(color="#113399")
        + facet_grid(rows="row", cols="col")
    ).build()
    assert "#113399" in fig_ov_grid.to_svg()
