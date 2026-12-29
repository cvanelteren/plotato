"""Wave 3 behavioral tests for pcolormesh, datashade, contour, fields, and imshow."""

from __future__ import annotations

import warnings
from types import SimpleNamespace

import numpy as np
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


def test_pcolormesh_modes_transpose_inbounds_curvilinear_and_edges() -> None:
    """pcolormesh handles kwargs-only, transpose, curvilinear inbounds, warnings, and tuple edgecolors/lw."""
    fig, ax = plt.subplots(figsize=(5.0, 3.6))
    z = np.arange(20.0).reshape(4, 5)
    x = np.linspace(4.0, 0.0, 5)  # descending x triggers auto-flip
    y = np.linspace(0.0, 3.0, 4)

    # Conflicting mode flags and qualitative + discrete=False emit UserWarning
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        m1 = ax.pcolormesh(
            x=x,
            y=y,
            z=z,
            sequential=True,
            diverging=True,
            edgecolor=(0.1, 0.2, 0.3, 1.0),
            linewidth=[0.6, 0.8],
        )
        assert m1.vmin <= m1.vmax
        ax.pcolormesh(z=z, qualitative=True, discrete=False, transpose=True)
    assert len(caught) >= 2

    # Error on wrong positional count
    with pytest.raises(TypeError, match="pcolormesh"):
        ax.pcolormesh(x, y)

    # Rectilinear inbounds=True restricts auto vmin/vmax to visible window
    fig2, ax2 = plt.subplots(figsize=(4.5, 3.2))
    zz = np.zeros((6, 6), dtype=float)
    zz[0, 0] = 500.0
    zz[2:4, 2:4] = np.array([[10.0, 12.0], [14.0, 16.0]])
    ax2.format(xlim=(1.5, 3.5), ylim=(1.5, 3.5))
    m_ib = ax2.pcolormesh(np.arange(6.0), np.arange(6.0), zz, inbounds=True)
    assert m_ib.vmax < 100.0

    # Curvilinear inbounds=True (corners shape (nr+1, nc+1))
    fig3, ax3 = plt.subplots(figsize=(4.5, 3.2))
    xc, yc = np.meshgrid(np.linspace(0, 5, 6), np.linspace(0, 5, 6))
    xc = xc + 0.15 * yc
    zc = np.arange(25.0).reshape(5, 5)
    zc[4, 4] = 999.0
    ax3.format(xlim=(0.0, 2.5), ylim=(0.0, 2.5))
    m_curv = ax3.pcolormesh(xc, yc, zc, inbounds=True, transpose=True)
    assert m_curv.vmax < 500.0
    svg = fig3.to_svg()
    assert svg.startswith("<svg") and "<path" in svg or "<polygon" in svg


def test_datashade_norms_categorical_validation_and_palettes() -> None:
    """datashade covers scalar bins/resolution, PowerNorm/linear norm, categorical modes, and validation errors."""
    rng = np.random.default_rng(123)
    x = rng.normal(size=120)
    y = rng.normal(size=120)
    fig, ax = plt.subplots(figsize=(4.5, 3.2))

    # Validation errors
    with pytest.raises(ValueError, match="at most one"):
        ax.datashade(x, y, bins=32, resolution=32)
    with pytest.raises(ValueError, match="bins/resolution"):
        ax.datashade(x, y, bins=(10, 20, 30))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="kind"):
        ax.datashade(x, y, kind="hex")
    with pytest.raises(ValueError, match="agg"):
        ax.datashade(x, y, agg="median_nope")
    with pytest.raises(ValueError, match="spread"):
        ax.datashade(x, y, spread=-1)
    with pytest.raises(ValueError, match="kind='points'"):
        ax.datashade(x, y, categories=np.zeros(120, dtype=int), kind="lines")
    with pytest.raises(ValueError, match="combine"):
        ax.datashade(x, y, categories=np.zeros(120, dtype=int), values=x)
    with pytest.raises(ValueError, match="length"):
        ax.datashade(x, y, categories=np.zeros(10, dtype=int))

    # Scalar int bins + PowerNorm + LinearNorm + 2D input ravel
    m_pow = ax.datashade(
        x.reshape(12, 10),
        y.reshape(12, 10),
        bins=24,
        norm=plt.PowerNorm(gamma=0.6, vmin=0.0, vmax=20.0),
    )
    assert m_pow.total_binned > 0
    m_lin = ax.datashade(x, y, resolution=24, norm=plt.Normalize(vmin=0.0, vmax=15.0))
    assert m_lin.total_binned > 0

    # Categorical: string labels with default cycle & explicit sequence, integer non-contiguous map, large sparse ints, errors
    cats_str = np.array(["A", "B", "C"] * 40)
    m_cat_str = ax.datashade(x, y, categories=cats_str, bins=24)
    assert m_cat_str.total_binned > 0
    with pytest.raises(ValueError, match="smaller than unique"):
        ax.datashade(x, y, categories=cats_str, color_key=["#ff0000"], bins=24)

    # Non-contiguous integer dict color_key + missing key error
    cats_noncontig = np.array([10, 20] * 60, dtype=np.int64)
    m_nc = ax.datashade(
        x,
        y,
        categories=cats_noncontig,
        color_key={10: "#2563eb", 20: "#dc2626"},
        bins=24,
    )
    assert m_nc.total_binned > 0
    with pytest.raises(ValueError, match="missing from color_key"):
        ax.datashade(
            x, y, categories=cats_noncontig, color_key={10: "#2563eb"}, bins=24
        )

    # Large sparse integer codes (>=4096) remap cleanly without huge palette
    cats_large = np.array([5000, 6000] * 60, dtype=np.uint64)
    m_lg = ax.datashade(x, y, categories=cats_large, bins=24)
    assert m_lg.total_binned > 0

    # Object array of valid ints + invalid negative/bool/out-of-range checks
    cats_obj = np.array([0, 1] * 60, dtype=object)
    ax.datashade(x, y, categories=cats_obj, color_key=["#2563eb", "#dc2626"], bins=24)
    with pytest.raises(ValueError, match="non-negative"):
        ax.datashade(x, y, categories=np.array([-1, 0] * 60, dtype=np.int64), bins=24)
    with pytest.raises(ValueError, match="out of bounds"):
        ax.datashade(
            x,
            y,
            categories=np.array([0, 5] * 60, dtype=np.int64),
            color_key=["#2563eb"],
            bins=24,
        )
    assert fig.to_svg().startswith("<svg")


def test_contour_fields_triplot_barbs_quiverkey_and_imshow() -> None:
    """contour/contourf, triplot, barbs, quiverkey, clabel, and imshow cover positional/style/inbounds branches."""
    fig, axs = plt.subplots(2, 2, figsize=(7.0, 5.5))
    x1 = np.linspace(-2.0, 2.0, 12)
    y1 = np.linspace(-2.0, 2.0, 10)
    X, Y = np.meshgrid(x1, y1)
    Z = np.sin(X) * np.cos(Y)

    # contour with (Z, levels), (X, Y, Z, levels), cyclic/diverging/qualitative flags, warnings, scalar linestyle
    axs[0].contour(Z, 5, cyclic=True, linestyles="--")
    xc_edges, yc_edges = np.meshgrid(
        np.linspace(-2.0, 2.0, 13), np.linspace(-2.0, 2.0, 11)
    )
    cs = axs[0].contour(xc_edges, yc_edges, Z, [0.0, 0.4], diverging=True)
    axs[0].clabel(cs, size="small")
    with warnings.catch_warnings(record=True) as w_con:
        warnings.simplefilter("always")
        axs[0].contour(
            z=Z,
            levels=[-0.4, 0.0, 0.4],
            qualitative=True,
            positive=True,
            negative=True,
            nozero=True,
            locator="auto",
        )
    assert len(w_con) >= 1
    with pytest.raises(TypeError):
        axs[0].contour(X, Y, Z, 5, 99)

    # triplot with dict data, (x, y, fmt), (x, y, triangles), duck Triangulation object, and bad args
    tx = np.array([0.0, 1.0, 0.5, 1.5])
    ty = np.array([0.0, 0.0, 1.0, 1.0])
    tris = np.array([[0, 1, 2], [1, 3, 2]])
    axs[1].triplot("x", "y", data={"x": tx, "y": ty})
    axs[1].triplot(tx, ty, "k-")
    axs[1].triplot(tx, ty, tris)
    tri_obj = SimpleNamespace(x=tx, y=ty, triangles=tris)
    axs[1].triplot(tri_obj, "r--")
    with pytest.raises(TypeError):
        axs[1].triplot(tx)

    # barbs with 2D (U, V), 1D (U, V, C), string color in c, tuple increments, bool flip_barb, and error
    u2 = np.full((3, 3), 15.0)
    v2 = np.full((3, 3), 10.0)
    axs[2].barbs(u2, v2, c="#2563eb", barb_increments=(5.0, 10.0, 50.0), flip_barb=True)
    axs[2].barbs(np.array([10.0, 20.0]), np.array([5.0, 15.0]), np.array([1.0, 2.0]))
    with pytest.raises(ValueError):
        axs[2].barbs(u2, v2, barb_increments=(5.0, 10.0))
    with pytest.raises(TypeError):
        axs[2].barbs(u2)
    q = axs[2].quiver(
        np.array([0.0, 1.0]),
        np.array([0.0, 1.0]),
        np.array([1.0, 0.5]),
        np.array([0.5, 1.0]),
    )
    axs[2].quiverkey(q, 0.8, 0.9, 1.0, "1 m/s")

    # imshow: inbounds=True, inverted extent, origin='lower' with cell labels, 3D error
    img = np.arange(25.0).reshape(5, 5)
    img[4, 4] = 999.0
    axs[3].format(xlim=(0.0, 2.5), ylim=(0.0, 2.5))
    m_im = axs[3].imshow(
        img, extent=[0.0, 4.0, 4.0, 0.0], origin="lower", inbounds=True, labels=True
    )
    assert m_im.vmax < 500.0
    with pytest.raises(ValueError):
        axs[3].imshow(np.zeros((2, 2, 2)))

    svg = fig.to_svg()
    assert svg.startswith("<svg") and "1 m/s" in svg
