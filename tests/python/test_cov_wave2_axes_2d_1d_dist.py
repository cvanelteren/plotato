"""Wave 2 behavioral coverage tests for 2D style, 1D line/scatter emit, and dist plots."""

from __future__ import annotations

import json
from collections.abc import Iterator

import numpy as np
import pytest

import plotato as plt
from plotato.colors import Colormap
from plotato.scales import DiscreteNorm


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


def test_resolve_2d_style_colors_norms_robust_levels_and_annotations() -> None:
    fig, ax = plt.subplots(refwidth=3.2)
    z = np.array(
        [
            [-4.0, -1.0, 0.0, 2.0],
            [-2.0, 0.5, 1.5, 6.0],
            [np.nan, 1.0, 3.0, 10.0],
        ],
        dtype=np.float64,
    )

    # Validation errors
    with pytest.raises(ValueError, match="extend"):
        ax._resolve_2d_style(z, extend="invalid")
    with pytest.raises(ValueError, match="norm.*vcenter|vcenter"):
        ax._resolve_2d_style(z, norm="log", vcenter=0.0)

    # String & list colors -> Colormap; robust bool, scalar (<50 and >50), tuple; all-NaN fallback
    m_str = ax._resolve_2d_style(z, colors="#2563eb", robust=True)
    assert m_str.vmin > -4.0 and m_str.vmax < 10.0
    m_list = ax._resolve_2d_style(z, colors=["#1d4ed8", "#f8fafc", "#dc2626"], robust=5)
    assert m_list.vmin < m_list.vmax
    m_pct_hi = ax._resolve_2d_style(z, robust=90.0)
    assert m_pct_hi.vmin < m_pct_hi.vmax
    m_tup = ax._resolve_2d_style(z, robust=(10.0, 90.0))
    assert m_tup.vmin < m_tup.vmax
    m_nan = ax._resolve_2d_style(np.full((2, 2), np.nan))
    assert (m_nan.vmin, m_nan.vmax) == (0.0, 1.0)

    # Cmap categories: cyclic, diverging, qualitative, sequential, positive, negative, symmetric
    m_cyc = ax._resolve_2d_style(np.array([0.0, 3.0]), cyclic=True)
    assert m_cyc.colormap is not None
    m_div = ax._resolve_2d_style(np.array([1.0, 5.0]), diverging=True)
    assert m_div.colormap is not None
    m_qual = ax._resolve_2d_style(np.array([1.0, 5.0]), qualitative=True)
    assert m_qual.colormap is not None
    m_pos = ax._resolve_2d_style(np.array([2.0, 5.0]), positive=True)
    assert m_pos.vmin == pytest.approx(0.0)
    m_neg = ax._resolve_2d_style(np.array([-5.0, -2.0]), negative=True)
    assert m_neg.vmax == pytest.approx(0.0)
    m_sym = ax._resolve_2d_style(np.array([-2.0, 6.0]), symmetric=True)
    assert (m_sym.vmin, m_sym.vmax) == pytest.approx((-6.0, 6.0))

    # vcenter, values_centers, nozero, dict boundary norm, norm_kw, custom discrete Colormap
    m_vc = ax._resolve_2d_style(
        z, vcenter=0.5, levels=[-4.0, -2.0, 0.0, 2.0, 6.0], nozero=True
    )
    assert isinstance(m_vc.norm, DiscreteNorm)
    assert 0.0 not in (m_vc.levels or [])

    m_vc_centers = ax._resolve_2d_style(z, values_centers=[0.0, 2.0, 4.0, 6.0])
    assert m_vc_centers.levels is not None and len(m_vc_centers.levels) == 5

    m_dict_b = ax._resolve_2d_style(
        z, norm={"kind": "boundary", "boundaries": [-3.0, 0.0, 3.0, 6.0]}
    )
    assert m_dict_b.levels == pytest.approx([-3.0, 0.0, 3.0, 6.0])

    m_norm_kw = ax._resolve_2d_style(
        np.array([1.0, 10.0, 100.0]),
        norm="linear",
        norm_kw={"vmin": 0.0, "vmax": 100.0},
    )
    assert (m_norm_kw.vmin, m_norm_kw.vmax) == pytest.approx((0.0, 100.0))

    disc_cm = Colormap(["#2563eb", "#10b981", "#f59e0b", "#ef4444"], discrete=4)
    m_disc_cm = ax._resolve_2d_style(z, cmap=disc_cm, discrete=True)
    assert m_disc_cm.levels is not None and len(m_disc_cm.levels) >= 3

    # Dark theme + facecolor + callable/percent/format-spec cell annotations
    fig_d, ax_d = plt.subplots(refwidth=3.2, theme="dark")
    mat = np.array([[0.1, 0.9], [np.nan, 0.5]])
    m_hm = ax_d.heatmap(mat, cmap="viridis", labels=lambda v: f"{v * 100:.0f}%")
    assert m_hm is not None
    ax_d._annotate_2d_cells(
        mat,
        np.array([0.0, 1.0]),
        np.array([0.0, 1.0]),
        m_hm,
        fmt="%.1f",
        labels_kw={"color": "#fde047", "fontsize": 8.0},
    )
    ax_d._facecolor = "#1e293b"
    ax_d._annotate_2d_cells(
        mat,
        np.array([0.0, 1.0]),
        np.array([0.0, 1.0]),
        m_hm,
        fmt=".2f",
    )
    ax_d._facecolor = "not-a-color"
    ax_d._annotate_2d_cells(
        mat,
        np.array([0.0, 1.0]),
        np.array([0.0, 1.0]),
        m_hm,
        fmt=".1f",
    )
    svg_d = fig_d.to_svg()
    assert "90%" in svg_d and "0.50" in svg_d


def test_draw_2d_stat_reduction_all_envelopes_and_scatter_2d() -> None:
    rng = np.random.default_rng(7)
    x = np.arange(5, dtype=np.float64)
    y_2d = rng.normal(loc=2.0, scale=0.8, size=(5, 20))

    fig, ax = plt.subplots(refwidth=3.2)
    center = ax._draw_2d_stat_reduction(
        x,
        y_2d,
        means=True,
        medians=False,
        barstds=True,
        boxstds=True,
        shadestds=True,
        fadestds=True,
        barpctiles=False,
        boxpctiles=False,
        shadepctiles=False,
        fadepctiles=False,
        color="#2563eb",
        alpha=0.9,
        zorder=2,
    )
    assert center.shape == (5,)
    assert np.allclose(center, np.mean(y_2d, axis=1))

    # Percentile paths + transposed (rows = trials, cols = x)
    fig2, ax2 = plt.subplots(refwidth=3.2)
    center_med = ax2._draw_2d_stat_reduction(
        x,
        y_2d.T,
        means=False,
        medians=False,
        barstds=False,
        boxstds=False,
        shadestds=False,
        fadestds=False,
        barpctiles=True,
        boxpctiles=True,
        shadepctiles=True,
        fadepctiles=True,
        color="#0f766e",
        alpha=0.8,
        zorder=3,
    )
    assert center_med.shape == (5,)
    assert np.allclose(center_med, np.median(y_2d.T, axis=0))

    # 2D scatter with stat reduction & 2D column-wise scatter (2D x, s, c)
    fig3, axs3 = plt.subplots(ncols=2, refwidth=2.8)
    h_stat = axs3[0].scatter(
        y_2d.T,
        means=True,
        shadestds=True,
        barstds=True,
        color="#dc2626",
        label="Mean",
        legend="ul",
    )
    assert h_stat is not None

    x2 = np.column_stack([x, x + 0.2])
    y2 = np.column_stack([x * 1.1, x * 0.9 + 1.0])
    s2 = np.full_like(y2, 24.0)
    c2 = np.column_stack([np.linspace(0.0, 1.0, 5), np.linspace(1.0, 2.0, 5)])
    m_sc = axs3[1].scatter(x2, y2, s=s2, c=c2, cmap="viridis", label="Cols")
    assert m_sc is not None

    # Transformed scatter (transAxes)
    h_tf = axs3[1].scatter(
        [0.2, 0.8],
        [0.2, 0.8],
        c=[0.1, 0.9],
        cmap="plasma",
        transform=axs3[1].transAxes,
        label="AxesPts",
    )
    assert h_tf is not None
    svg3 = fig3.to_svg()
    assert "Mean" in svg3 and "<circle" in svg3


def test_axes_1d_emit_fast_path_negpos_and_rasterize() -> None:
    fig, axs = plt.subplots(ncols=2, refwidth=3.0)
    x = np.linspace(0.0, 6.0, 40)
    y = np.sin(x)

    # Fast 1D numpy path: dashes, capstyle, drawstyle="steps-mid" / "steps", legend
    h1 = axs[0].plot(
        x,
        y,
        color=(0.15, 0.39, 0.92),
        dashes=(4.0, 2.0),
        dash_capstyle="round",
        drawstyle="steps-mid",
        marker="o",
        mfc=(0.95, 0.62, 0.04),
        mec=(0.06, 0.09, 0.16),
        mew=0.8,
        label="Stepped",
        legend="ur",
    )
    assert len(h1) == 1
    h2 = axs[0].plot(x, y * 0.5, solid_capstyle="butt", drawstyle="steps", label="Pre")
    assert len(h2) == 1

    # negpos with single-point finite run + crossing segments + NaN gap
    x_np = np.array([0.0, np.nan, 1.0, 2.0, 3.0, 4.0], dtype=np.float64)
    y_np = np.array([1.2, np.nan, -1.0, 1.5, -0.5, 2.0], dtype=np.float64)
    axs[1].plot(
        x_np, y_np, negpos=True, poscolor="#16a34a", negcolor="#dc2626", label="NP"
    )

    # Rasterized plot: unexpected kwarg error, missing y error, grouped hue with values, multi-arg, 2D y
    fig_r, axs_r = plt.subplots(ncols=3, refwidth=2.6)
    with pytest.raises(TypeError, match="unexpected keyword"):
        axs_r[0].plot(x, y, rasterize=True, bogus_kw=123)
    with pytest.raises(ValueError, match="requires y data"):
        axs_r[0].plot(rasterize=True)

    # Grouped hue rasterize with values & mismatched length error
    tbl = {
        "x": np.tile(np.linspace(0.0, 5.0, 20), 2),
        "y": np.concatenate(
            [np.sin(np.linspace(0.0, 5.0, 20)), np.cos(np.linspace(0.0, 5.0, 20))]
        ),
        "g": ["A"] * 20 + ["B"] * 20,
        "v": np.linspace(0.0, 1.0, 40),
    }
    m_r0 = axs_r[0].plot(
        data=tbl, x="x", y="y", hue="g", values="v", rasterize=True, nx=32, ny=32
    )
    assert m_r0 is not None
    with pytest.raises(ValueError, match="values length"):
        axs_r[0].plot(
            data=tbl,
            x="x",
            y="y",
            hue="g",
            values=np.ones(5),
            rasterize=True,
        )

    # Multi-positional args (>3) including format string & 2D array
    y_2col = np.column_stack([np.sin(x), np.cos(x)])
    m_r1 = axs_r[1].plot(x, y, "r-", x, y_2col, rasterize=True, nx=32, ny=32)
    assert m_r1 is not None

    # 2D y with single rasterize call and values
    m_r2 = axs_r[2].plot(
        x, y_2col, rasterize=True, values=np.linspace(0.0, 1.0, 80), nx=32, ny=32
    )
    assert m_r2 is not None

    # Empty array rasterize with mismatched values
    with pytest.raises(ValueError, match="mismatched data lengths"):
        axs_r[2].plot(np.array([]), np.array([]), rasterize=True, values=[1.0])
    # Empty grouped hue rasterize with mismatched values
    with pytest.raises(ValueError, match="values length"):
        axs_r[2].plot(
            data={"x": [], "y": [], "g": []},
            x="x",
            y="y",
            hue="g",
            rasterize=True,
            values=[1.0],
        )

    svg = fig.to_svg()
    assert "#16a34a" in svg.lower() and "#dc2626" in svg.lower()
    assert "<image" in fig_r.to_svg()


def test_axes_stats_dist_grouped_hue_dataframe_and_vector_styles() -> None:
    rng = np.random.default_rng(11)
    # Grouped box & split violin with hue + category + custom color list + hatch
    df_dict = {
        "group": ["G1"] * 20 + ["G2"] * 20,
        "val": np.concatenate([rng.normal(0.0, 1.0, 20), rng.normal(2.0, 1.2, 20)]),
        "hue": (["H1"] * 10 + ["H2"] * 10) * 2,
    }
    fig, axs = plt.subplots(nrows=2, ncols=2, refwidth=2.8)
    axs[0, 0].boxplot(
        data=df_dict,
        x="group",
        y="val",
        hue="hue",
        color=["#2563eb", "#dc2626"],
        hatch="/",
    )
    axs[0, 1].violinplot(
        data=df_dict,
        x="group",
        y="val",
        hue="hue",
        split=True,
        horizontal=True,
        color="#0f766e",
    )

    # Hue-only without x category (both horizontal & vertical, with & without color)
    axs[1, 0].boxplot(data=df_dict, y="val", hue="hue", horizontal=True)
    axs[1, 0].violinplot(data=df_dict, y="val", hue="hue", color="#7c3aed")

    # Category-only (x & y, no hue)
    axs[1, 1].boxplot(data=df_dict, x="group", y="val", horizontal=False)
    axs[1, 1].violinplot(
        data=df_dict, x="group", y="val", color="#ea580c", horizontal=True
    )

    svg = fig.to_svg()
    assert "G1" in svg and "G2" in svg and "H1" in svg

    # Direct DataFrame, 2D ndarray, object ndarray, vector alpha/hatch, auto_width, missing dataset error
    pd = pytest.importorskip("pandas")
    fig2, axs2 = plt.subplots(ncols=3, share=False, refwidth=2.6)
    with pytest.raises(ValueError, match="dataset or data="):
        axs2[0].boxplot(None)

    df = pd.DataFrame({"Alpha": rng.normal(size=15), "Beta": rng.normal(1.0, size=15)})
    hs_df = axs2[0].boxplot(
        df,
        positions=[0.0, 0.5],
        alpha=[0.6, 0.9],
        hatch=["/", "x"],
        color=["#2563eb", "#16a34a"],
    )
    assert len(hs_df) == 2

    obj_arr = np.empty(2, dtype=object)
    obj_arr[0] = rng.normal(size=12)
    obj_arr[1] = rng.normal(2.0, size=18)
    hs_obj = axs2[1].boxplot(obj_arr, horizontal=True, labels=["S1", "S2"])
    assert len(hs_obj) == 2

    mat_2d = rng.normal(size=(20, 3))
    hs_2d = axs2[2].violinplot(mat_2d, color="#0284c7", horizontal=False)
    assert len(hs_2d) == 3

    spec2 = json.loads(fig2._handle.to_json())
    assert len(spec2["axes"]) == 3
    assert "Alpha" in fig2.to_svg() and "S1" in fig2.to_svg()
