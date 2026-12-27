"""Comprehensive tests for Matplotlib/UltraPlot transform object parity.

Covers ``ax.transAxes``, cached ``ax.transData``, ``fig.transFigure``,
``ax.get_xaxis_transform()``, ``ax.get_yaxis_transform()``, and full wiring across
``ax.text``, ``ax.annotate``, ``ax.add_patch``, ``ax.inset_axes``, ``fig.text``,
and ``ax.plot``.
"""

from __future__ import annotations

import inspect
import json
import typing

import numpy as np
import plotato as plt
import pytest
from plotato.axes import Axes, _Affine2D, _Bbox, _CompositeTransform
from plotato.figure import Figure
from plotato.patches import (
    Arc,
    Circle,
    Ellipse,
    FancyArrowPatch,
    FancyBboxPatch,
    Line2D,
    Polygon,
    Rectangle,
    Wedge,
)


def _assert_svg_and_png(fig: Figure) -> tuple[str, bytes]:
    svg = fig.to_svg()
    png = fig.to_png(backend="cpu")
    assert isinstance(svg, str) and "<svg" in svg[:256] and "</svg>" in svg
    assert (
        isinstance(png, bytes)
        and png.startswith(b"\x89PNG\r\n\x1a\n")
        and len(png) > 200
    )
    return svg, png


# ---------------------------------------------------------------------------
# 1. Identity, Caching, Sibling/Twin/Panel/Inset Isolation & Zero-Drift Metadata
# ---------------------------------------------------------------------------


def test_transform_identity_and_caching() -> None:
    fig1, ax1 = plt.subplots()
    fig2, axs = plt.subplots(1, 2)

    assert hasattr(ax1, "transAxes")
    assert hasattr(ax1, "transData")
    assert hasattr(ax1, "get_xaxis_transform")
    assert hasattr(ax1, "get_yaxis_transform")
    assert hasattr(fig1, "transFigure")

    # Cached per-Axes and per-Figure
    assert ax1.transAxes is ax1.transAxes
    assert ax1.transData is ax1.transData
    assert fig1.transFigure is fig1.transFigure
    assert ax1.get_xaxis_transform() is ax1.get_xaxis_transform()
    assert ax1.get_yaxis_transform() is ax1.get_yaxis_transform()

    # Coordinate system tags & owner back-references
    assert ax1.transAxes._plotato_coord_system == "axes"
    assert ax1.transAxes._ax is ax1
    assert ax1.transData._plotato_coord_system == "data"
    assert ax1.transData._ax is ax1
    assert fig1.transFigure._plotato_coord_system == "figure"
    assert fig1.transFigure._figure is fig1
    assert ax1.get_xaxis_transform()._plotato_coord_system == "xaxis"
    assert ax1.get_xaxis_transform()._ax is ax1
    assert ax1.get_yaxis_transform()._plotato_coord_system == "yaxis"
    assert ax1.get_yaxis_transform()._ax is ax1

    # Inverted transforms do not masquerade as forward coordinate tags
    assert ax1.transAxes.inverted()._plotato_coord_system is None
    assert ax1.transData.inverted()._plotato_coord_system is None
    assert fig1.transFigure.inverted()._plotato_coord_system is None
    assert ax1.get_xaxis_transform().inverted()._plotato_coord_system is None
    assert ax1.get_yaxis_transform().inverted()._plotato_coord_system is None

    # Distinct across sibling axes and distinct figures
    assert axs[0].transAxes is not axs[1].transAxes
    assert axs[0].transData is not axs[1].transData
    assert axs[0].get_xaxis_transform() is not axs[1].get_xaxis_transform()
    assert axs[0].get_yaxis_transform() is not axs[1].get_yaxis_transform()
    assert fig1.transFigure is not fig2.transFigure

    # Twins, panels, and insets each get their own cached transforms pointing to their own _id
    twx = axs[0].twinx()
    twy = axs[0].twiny()
    pan = axs[0].panel("r", width=0.5)
    ins = axs[1].inset_axes([0.5, 0.5, 0.4, 0.4])

    for child in (twx, twy, pan, ins):
        assert child.transAxes is child.transAxes
        assert child.transData is child.transData
        assert child.transAxes._ax is child
        assert child.transData._ax is child
        assert child.transAxes is not axs[0].transAxes
        assert child.transAxes is not axs[1].transAxes

    with pytest.raises(ValueError, match="which must be"):
        ax1.get_xaxis_transform(which="invalid")
    with pytest.raises(ValueError, match="which must be"):
        ax1.get_yaxis_transform(which="invalid")


def test_zero_drift_class_metadata() -> None:
    assert Axes.__mro__[0] is Axes
    assert Axes.__mro__[-1] is object
    assert Figure.__mro__[0] is Figure
    assert Figure.__mro__[-1] is object

    assert Axes.transAxes.fget is not None
    assert Axes.transData.fget is not None
    assert Figure.transFigure.fget is not None

    assert Axes.transAxes.fget.__module__ == "plotato.axes"
    assert Axes.transAxes.fget.__qualname__ == "Axes.transAxes"
    assert Axes.transData.fget.__module__ == "plotato.axes"
    assert Axes.transData.fget.__qualname__ == "Axes.transData"
    assert Axes.get_xaxis_transform.__module__ == "plotato.axes"
    assert Axes.get_xaxis_transform.__qualname__ == "Axes.get_xaxis_transform"
    assert Axes.get_yaxis_transform.__module__ == "plotato.axes"
    assert Axes.get_yaxis_transform.__qualname__ == "Axes.get_yaxis_transform"
    assert Figure.transFigure.fget.__module__ == "plotato.figure"
    assert Figure.transFigure.fget.__qualname__ == "Figure.transFigure"

    if hasattr(Axes.get_xaxis_transform.__code__, "co_qualname"):
        assert (
            Axes.get_xaxis_transform.__code__.co_qualname == "Axes.get_xaxis_transform"
        )
        assert (
            Axes.get_yaxis_transform.__code__.co_qualname == "Axes.get_yaxis_transform"
        )

    assert "transAxes" in inspect.getsource(Axes.transAxes.fget)
    assert "get_xaxis_transform" in inspect.getsource(Axes.get_xaxis_transform)
    assert "transFigure" in inspect.getsource(Figure.transFigure.fget)

    hints_x = typing.get_type_hints(Axes.get_xaxis_transform)
    hints_y = typing.get_type_hints(Axes.get_yaxis_transform)
    assert "return" in hints_x and "return" in hints_y


# ---------------------------------------------------------------------------
# 2. Numeric Transform & Round-Trip Accuracy
# ---------------------------------------------------------------------------


def test_numeric_roundtrip_and_consistency() -> None:
    fig, ax = plt.subplots(figsize=(6.0, 4.0), dpi=144.0)
    ax.plot([10.0, 30.0], [-5.0, 15.0])
    ax.set_xlim(10.0, 30.0)
    ax.set_ylim(-5.0, 15.0)

    lay = json.loads(fig.layout_json())
    pb = lay["axes"][0]["plot_box"]
    scale = float(lay["dpi"]) / 72.0
    fig_h_pt = float(lay["figure_height_pt"])
    bx = float(pb["x"]) * scale
    by = (fig_h_pt - (float(pb["y"]) + float(pb["height"]))) * scale
    bw = float(pb["width"]) * scale
    bh = float(pb["height"]) * scale
    fw = float(lay["figure_width_pt"]) * scale
    fh = fig_h_pt * scale

    # transAxes corners & midpoint
    assert ax.transAxes.transform((0.0, 0.0)) == pytest.approx([bx, by])
    assert ax.transAxes.transform((1.0, 1.0)) == pytest.approx([bx + bw, by + bh])
    assert ax.transAxes.transform((0.25, 0.75)) == pytest.approx(
        [bx + 0.25 * bw, by + 0.75 * bh]
    )

    # transAxes matches transData at axis bounds and get_window_extent()
    win = ax.get_window_extent()
    assert ax.transData.transform((10.0, -5.0)) == pytest.approx(
        ax.transAxes.transform((0.0, 0.0))
    )
    assert ax.transData.transform((30.0, 15.0)) == pytest.approx(
        ax.transAxes.transform((1.0, 1.0))
    )
    assert ax.transAxes.transform((0.0, 0.0)) == pytest.approx([win.x0, win.y0])
    assert ax.transAxes.transform((1.0, 1.0)) == pytest.approx([win.x1, win.y1])

    # transFigure corners & midpoint
    assert fig.transFigure.transform((0.0, 0.0)) == pytest.approx([0.0, 0.0])
    assert fig.transFigure.transform((1.0, 1.0)) == pytest.approx([fw, fh])
    assert fig.transFigure.transform((0.5, 0.25)) == pytest.approx(
        [0.5 * fw, 0.25 * fh]
    )

    # Blended xaxis / yaxis transforms
    xtr = ax.get_xaxis_transform()
    ytr = ax.get_yaxis_transform()
    assert xtr.transform((20.0, 0.25)) == pytest.approx(
        [ax.transData.transform((20.0, 0.0))[0], ax.transAxes.transform((0.0, 0.25))[1]]
    )
    assert ytr.transform((0.75, 5.0)) == pytest.approx(
        [ax.transAxes.transform((0.75, 0.0))[0], ax.transData.transform((0.0, 5.0))[1]]
    )

    # 2D batch round-trips for all 5 transforms
    pts_unit = np.array([[0.0, 0.0], [0.25, 0.75], [0.5, 0.5], [1.0, 1.0]])
    pts_data = np.array([[10.0, -5.0], [15.0, 10.0], [20.0, 5.0], [30.0, 15.0]])
    pts_xmix = np.array([[12.0, 0.1], [25.0, 0.9]])
    pts_ymix = np.array([[0.2, -2.0], [0.8, 12.0]])

    for tr, pts in (
        (ax.transAxes, pts_unit),
        (ax.transData, pts_data),
        (fig.transFigure, pts_unit),
        (xtr, pts_xmix),
        (ytr, pts_ymix),
    ):
        px = tr.transform(pts)
        assert px.shape == pts.shape
        back = tr.inverted().transform(px)
        assert np.allclose(back, pts, atol=1e-9)
        # Single point helper & bbox transform
        pt0 = tr.transform_point(pts[0])
        assert np.allclose(pt0, px[0], atol=1e-9)
        bb = _Bbox.from_extents(pts[0, 0], pts[0, 1], pts[-1, 0], pts[-1, 1])
        tbb = tr.transform_bbox(bb)
        assert isinstance(tbb, _Bbox)

    # Composition via `+`
    axes_to_data = ax.transAxes + ax.transData.inverted()
    assert isinstance(axes_to_data, _CompositeTransform)
    assert axes_to_data.transform((0.5, 0.5)) == pytest.approx([20.0, 5.0])
    assert axes_to_data.inverted().transform((20.0, 5.0)) == pytest.approx([0.5, 0.5])

    shifted = ax.transAxes + _Affine2D().translate(12.0, -8.0)
    assert shifted.transform((0.0, 0.0)) == pytest.approx([bx + 12.0, by - 8.0])

    fig_shifted = fig.transFigure + _Affine2D().translate(5.0, 10.0)
    assert fig_shifted.transform((0.5, 0.5)) == pytest.approx(
        [0.5 * fw + 5.0, 0.5 * fh + 10.0]
    )


def test_transforms_on_twins_panels_insets_and_inverted_axes() -> None:
    fig, axs = plt.subplots(1, 2)
    axs[0].plot([0.0, 10.0], [0.0, 100.0])
    axs[0].set_xlim(0.0, 10.0)
    axs[0].set_ylim(0.0, 100.0)
    tw = axs[0].twinx()
    tw.set_ylim(500.0, 600.0)
    pan = axs[0].panel("r", width=0.5)
    pan.set_xlim(0.0, 2.0)
    ins = axs[1].inset_axes([0.4, 0.4, 0.5, 0.5])
    ins.set_xlim(1.0, 3.0)
    ins.set_ylim(4.0, 8.0)

    # Twin shares plot box with host, has its own y bounds
    assert tw.transAxes.transform((0.5, 0.5)) == pytest.approx(
        axs[0].transAxes.transform((0.5, 0.5))
    )
    assert tw.transData.transform((5.0, 550.0)) == pytest.approx(
        tw.transAxes.transform((0.5, 0.5))
    )

    # Panel and inset have distinct plot boxes from host axes
    assert not np.allclose(
        pan.transAxes.transform((0.5, 0.5)), axs[0].transAxes.transform((0.5, 0.5))
    )
    assert not np.allclose(
        ins.transAxes.transform((0.5, 0.5)), axs[1].transAxes.transform((0.5, 0.5))
    )
    assert ins.transData.transform((2.0, 6.0)) == pytest.approx(
        ins.transAxes.transform((0.5, 0.5))
    )

    # Inverted axis flips transData endpoints relative to transAxes
    fig_inv, ax_inv = plt.subplots()
    ax_inv.plot([0.0, 10.0], [0.0, 20.0])
    ax_inv.set_xlim(10.0, 0.0)
    ax_inv.set_ylim(0.0, 20.0)
    assert ax_inv.transData.transform((10.0, 0.0)) == pytest.approx(
        ax_inv.transAxes.transform((0.0, 0.0))
    )
    assert ax_inv.transData.transform((0.0, 0.0)) == pytest.approx(
        ax_inv.transAxes.transform((1.0, 0.0))
    )


# ---------------------------------------------------------------------------
# 3. End-to-End Wiring: ax.text, fig.text, ax.annotate, ax.add_patch, inset_axes
# ---------------------------------------------------------------------------


def test_single_subplot_bridge_repro_and_text_transforms() -> None:
    """Exact single-subplot repro plus all transform variants on ax.text and fig.text."""
    fig, ax = plt.subplots()
    ax.plot([0.0, 10.0], [0.0, 100.0])

    ax.text(0.05, 0.92, "AxesLabel", transform=ax.transAxes, ha="left", va="top")
    ax.text(0.5, 0.98, "FigLabel", transform=fig.transFigure, ha="center", va="top")
    ax.text(5.0, 50.0, "DataLabel", transform=ax.transData, ha="center")
    ax.text(7.5, 0.85, "XBlendLabel", transform=ax.get_xaxis_transform(), ha="center")
    ax.text(0.12, 30.0, "YBlendLabel", transform=ax.get_yaxis_transform(), ha="left")
    fig.text(0.02, 0.02, "FigFooter", transform=fig.transFigure)
    fig.text(0.95, 0.08, "FigViaAxes", transform=ax.transAxes, ha="right")

    # Late limit update must keep blended transforms synced to new limits
    ax.set_xlim(0.0, 20.0)
    ax.set_ylim(0.0, 200.0)

    svg, _png = _assert_svg_and_png(fig)
    for token in (
        "AxesLabel",
        "FigLabel",
        "DataLabel",
        "XBlendLabel",
        "YBlendLabel",
        "FigFooter",
        "FigViaAxes",
    ):
        assert token in svg

    spec = json.loads(fig._handle.to_json())
    anns = spec["axes"][0]["annotations"]
    by_text = {a["text"]: a for a in anns}
    assert by_text["AxesLabel"]["in_axes_fraction"] is True
    assert by_text["AxesLabel"]["x"] == pytest.approx(0.05)
    assert by_text["AxesLabel"]["y"] == pytest.approx(0.92)
    assert by_text["FigViaAxes"]["in_axes_fraction"] is True
    assert by_text["DataLabel"]["in_axes_fraction"] is False
    assert by_text["DataLabel"]["x"] == pytest.approx(5.0)
    assert by_text["DataLabel"]["y"] == pytest.approx(50.0)
    # Synced against late ylim=(0, 200) and xlim=(0, 20)
    assert by_text["XBlendLabel"]["x"] == pytest.approx(7.5)
    assert by_text["XBlendLabel"]["y"] == pytest.approx(0.85 * 200.0)
    assert by_text["YBlendLabel"]["x"] == pytest.approx(0.12 * 20.0)
    assert by_text["YBlendLabel"]["y"] == pytest.approx(30.0)


def test_multi_subplot_cross_axes_and_cross_figure_transforms() -> None:
    fig, axs = plt.subplots(1, 2)
    axs[0].plot([0.0, 1.0], [0.0, 1.0])
    axs[1].plot([0.0, 10.0], [0.0, 10.0])

    # Passing sibling axes' transAxes routes cleanly to sibling axes on the same figure
    axs[0].text(0.5, 0.5, "OnAx1", transform=axs[1].transAxes, ha="center")
    axs[1].annotate(
        "CrossAnn",
        xy=(0.2, 0.8),
        xycoords=axs[0].transAxes,
        textcoords=axs[1].transAxes,
        xytext=(0.5, 0.5),
        arrowprops={"arrowstyle": "->", "color": "#222222"},
    )
    svg, _png = _assert_svg_and_png(fig)
    assert "OnAx1" in svg
    assert "CrossAnn" in svg

    spec = json.loads(fig._handle.to_json())
    assert any(a["text"] == "OnAx1" for a in spec["axes"][1]["annotations"])

    # Cross-figure transforms raise a clear ValueError
    other_fig, other_ax = plt.subplots()
    with pytest.raises(ValueError, match="different Figure"):
        axs[0].text(0.5, 0.5, "Bad", transform=other_ax.transAxes)
    with pytest.raises(ValueError, match="different Figure"):
        axs[0].text(0.5, 0.5, "BadFig", transform=other_fig.transFigure)
    with pytest.raises(ValueError, match="different Figure"):
        fig.text(0.5, 0.5, "BadFigText", transform=other_ax.transAxes)
    with pytest.raises(ValueError, match="different Figure"):
        axs[0].annotate("BadAnn", xy=(0.5, 0.5), xycoords=other_ax.transAxes)
    with pytest.raises(ValueError, match="different Figure"):
        axs[0].add_patch(Rectangle((0.1, 0.1), 0.2, 0.2, transform=other_ax.transAxes))
    with pytest.raises(ValueError, match="different Figure"):
        axs[0].inset_axes([0.5, 0.5, 0.3, 0.3], transform=other_fig.transFigure)


def test_annotate_all_transform_objects() -> None:
    fig, ax = plt.subplots()
    ax.plot([0.0, 10.0], [0.0, 100.0])
    ax.set_xlim(0.0, 10.0)
    ax.set_ylim(0.0, 100.0)

    ax.annotate("PlainAxes", xy=(0.1, 0.9), xycoords=ax.transAxes)
    ax.annotate(
        "ArrowAxes",
        xy=(0.8, 0.8),
        xytext=(0.2, 0.2),
        xycoords=ax.transAxes,
        textcoords=ax.transAxes,
        arrowprops={"arrowstyle": "->", "color": "#1f77b4"},
    )
    ax.annotate("ViaTransform", xy=(0.5, 0.5), transform=ax.transAxes)
    ax.annotate("FigAnn", xy=(0.5, 0.96), xycoords=fig.transFigure, ha="center")
    ax.annotate("DataAnn", xy=(5.0, 50.0), xycoords=ax.transData)
    ax.annotate("XAxisAnn", xy=(3.0, 0.9), xycoords=ax.get_xaxis_transform())
    ax.annotate("YAxisAnn", xy=(0.9, 60.0), xycoords=ax.get_yaxis_transform())
    ax.annotate(
        "TupleAnn",
        xy=(4.0, 0.5),
        xytext=(6.0, 0.75),
        xycoords=(ax.transData, ax.transAxes),
        textcoords=(ax.transData, ax.transAxes),
        arrowprops={"arrowstyle": "->", "color": "#d62728"},
    )

    svg, _png = _assert_svg_and_png(fig)
    for token in (
        "PlainAxes",
        "ArrowAxes",
        "ViaTransform",
        "FigAnn",
        "DataAnn",
        "XAxisAnn",
        "YAxisAnn",
        "TupleAnn",
    ):
        assert token in svg


def test_patches_all_primitives_with_transforms_and_late_limits_and_log() -> None:
    fig, ax = plt.subplots()
    # Add transAxes patches BEFORE plotting data to verify bounds exclusion & live sync!
    ax.add_patch(
        Rectangle(
            (0.05, 0.8),
            0.2,
            0.15,
            fc="#4c78a8",
            ec="#111111",
            transform=ax.transAxes,
        )
    )
    ax.add_patch(
        FancyArrowPatch(
            (0.1, 0.5),
            (0.9, 0.5),
            arrowstyle="->",
            color="#e45756",
            lw=1.6,
            transform=ax.transAxes,
        )
    )
    ax.add_patch(
        Circle(
            (0.75, 0.8),
            radius=0.06,
            fc="#54a24b",
            ec="#111111",
            transform=ax.transAxes,
        )
    )
    ax.add_patch(
        Polygon(
            [(0.35, 0.75), (0.45, 0.9), (0.55, 0.75)],
            fc="#f58518",
            ec="#222222",
            transform=ax.transAxes,
        )
    )
    ax.add_patch(
        Ellipse(
            (0.5, 0.25),
            0.2,
            0.1,
            fc="#b279a2",
            transform=ax.transAxes,
        )
    )
    ax.add_patch(
        FancyBboxPatch(
            (0.05, 0.1),
            0.2,
            0.12,
            boxstyle="round,pad=0.02,rounding_size=0.03",
            fc="#72b7b2",
            transform=ax.transAxes,
        )
    )
    ax.add_patch(
        Wedge((0.85, 0.2), 0.08, 0.0, 240.0, fc="#eeca3b", transform=ax.transAxes)
    )
    ax.add_patch(
        Arc(
            (0.85, 0.2),
            0.2,
            0.2,
            theta1=0.0,
            theta2=180.0,
            ec="#333333",
            transform=ax.transAxes,
        )
    )
    ax.add_line(
        Line2D(
            [0.1, 0.9], [0.05, 0.05], color="#222222", lw=1.2, transform=ax.transAxes
        )
    )
    # Blended xaxis & yaxis patches
    ax.add_patch(
        Rectangle(
            (20.0, 0.0),
            10.0,
            1.0,
            fc="#9ecae1",
            alpha=0.35,
            transform=ax.get_xaxis_transform(),
        )
    )
    ax.add_patch(
        Rectangle(
            (0.0, 100.0),
            1.0,
            200.0,
            fc="#fdae6b",
            alpha=0.25,
            transform=ax.get_yaxis_transform(),
        )
    )
    # Plot line using transAxes
    ax.plot([0.1, 0.9], [0.95, 0.95], color="#666666", ls="--", transform=ax.transAxes)

    # Now plot actual data and set late limits + log scale
    ax.plot([10.0, 50.0], [1.0, 1000.0], color="#000000")
    ax.set_xlim(10.0, 50.0)
    ax.set_ylim(1.0, 1000.0)
    ax.set_yscale("log")

    # Verify auto-limits were NOT polluted by [0, 1] transAxes patches
    assert ax.get_xlim() == pytest.approx((10.0, 50.0))
    assert ax.get_ylim() == pytest.approx((1.0, 1000.0))

    svg, _png = _assert_svg_and_png(fig)
    assert "#4c78a8" in svg
    assert "#e45756" in svg
    assert "#54a24b" in svg
    assert "#f58518" in svg

    # Verify first Rectangle polygon vertices were synced in log10 y-space!
    spec = json.loads(fig._handle.to_json())
    rect_poly = spec["axes"][0]["patches"][0]["Polygon"]["points"]
    xs = [pt[0] for pt in rect_poly]
    ys = [pt[1] for pt in rect_poly]
    assert min(xs) == pytest.approx(10.0 + 0.05 * 40.0, rel=1e-4)
    assert max(xs) == pytest.approx(10.0 + 0.25 * 40.0, rel=1e-4)
    # On log10([1, 1000]), v=0.8 -> 10**(0.8 * 3) = 10**2.4, v=0.95 -> 10**2.85
    assert min(ys) == pytest.approx(10.0**2.4, rel=1e-3)
    assert max(ys) == pytest.approx(10.0**2.85, rel=1e-3)


def test_inset_axes_with_transform_objects() -> None:
    fig, axs = plt.subplots(1, 2)
    axs[0].plot([0.0, 10.0], [0.0, 100.0])
    axs[0].set_xlim(0.0, 10.0)
    axs[0].set_ylim(0.0, 100.0)
    axs[1].plot([0.0, 1.0], [0.0, 1.0])

    ix_axes = axs[0].inset_axes([0.55, 0.55, 0.4, 0.4], transform=axs[0].transAxes)
    ix_axes.plot([1.0, 2.0], [10.0, 20.0])

    ix_data = axs[0].inset_axes([1.0, 10.0, 3.0, 30.0], transform=axs[0].transData)
    ix_data.plot([1.0, 2.0], [10.0, 20.0])

    ix_fig = axs[1].inset_axes([0.65, 0.55, 0.25, 0.3], transform=fig.transFigure)
    ix_fig.plot([0.0, 1.0], [0.0, 1.0])

    spec = json.loads(fig._handle.to_json())
    ins0 = spec["axes"][0]["insets"]
    assert len(ins0) == 2
    assert ins0[0]["bounds_frac"] == pytest.approx([0.55, 0.55, 0.4, 0.4])
    assert ins0[1]["bounds_frac"] == pytest.approx([0.1, 0.1, 0.3, 0.3])
    assert len(spec["axes"][1]["insets"]) == 1

    _assert_svg_and_png(fig)


# ---------------------------------------------------------------------------
# 4. QA Regression Tests (F1–F4 & Composite Cross-Figure Validation)
# ---------------------------------------------------------------------------


def test_f1_scale_aware_transdata_and_composites() -> None:
    # Log-scale x over [1, 1000]
    fig, ax = plt.subplots()
    ax.plot([1.0, 1000.0], [1.0, 10.0])
    ax.set_xscale("log")
    ax.set_xlim(1.0, 1000.0)
    ax.set_ylim(1.0, 10.0)

    p1 = ax.transData.transform((1.0, 1.0))[0]
    p10 = ax.transData.transform((10.0, 1.0))[0]
    p1000 = ax.transData.transform((1000.0, 1.0))[0]
    assert (p10 - p1) / (p1000 - p1) == pytest.approx(1.0 / 3.0, rel=1e-6)

    mid = (ax.transAxes + ax.transData.inverted()).transform((0.5, 0.5))
    assert mid[0] == pytest.approx(10.0**1.5, rel=1e-5)
    assert mid[1] == pytest.approx(5.5, rel=1e-5)

    # Composite transform fallback in ax.text respects log scale
    ax.text(0.5, 0.9, "C", transform=ax.transAxes + _Affine2D())
    spec = json.loads(fig._handle.to_json())
    ann = spec["axes"][0]["annotations"][-1]
    assert ann["x"] == pytest.approx(10.0**1.5, rel=1e-5)
    assert ann["y"] == pytest.approx(1.0 + 0.9 * 9.0, rel=1e-5)

    # Round-trip on symlog, asinh, and inverted log axes
    for scale_kind, vals in (
        ("symlog", [-100.0, -1.0, 0.0, 1.0, 100.0]),
        ("asinh", [-50.0, -0.5, 0.0, 0.5, 50.0]),
    ):
        f_sc, a_sc = plt.subplots()
        a_sc.plot(vals, [0.0, 1.0, 2.0, 3.0, 4.0])
        a_sc.set_xscale(scale_kind)
        a_sc.set_xlim(vals[0], vals[-1])
        pts = np.column_stack([vals, np.zeros(len(vals))])
        px = a_sc.transData.transform(pts)
        # Symmetric scale maps 0.0 to exact horizontal midpoint
        assert px[2, 0] == pytest.approx(
            a_sc.transAxes.transform((0.5, 0.0))[0], rel=1e-5
        )
        assert np.allclose(a_sc.transData.inverted().transform(px), pts, atol=1e-6)

    # Inverted log axis
    f_il, a_il = plt.subplots()
    a_il.plot([1.0, 1000.0], [0.0, 1.0])
    a_il.set_xscale("log")
    a_il.set_xlim(1000.0, 1.0)
    assert a_il.transData.transform((1000.0, 0.0))[0] == pytest.approx(
        a_il.transAxes.transform((0.0, 0.0))[0]
    )
    assert a_il.transData.transform((10.0, 0.0))[0] == pytest.approx(
        a_il.transAxes.transform((2.0 / 3.0, 0.0))[0], rel=1e-5
    )


def test_f2_bottom_origin_display_coordinate_consistency() -> None:
    from plotato.annotate_helpers import _get_layout_metrics_pt

    fig, ax = plt.subplots()
    ax.plot([0.0, 1.0], [0.0, 1.0])
    ax.format(title="T", xlabel="x")
    ins = ax.inset_axes([0.6, 0.6, 0.3, 0.3])

    # Inset origin maps to exact [0.6, 0.6] in parent axes coordinates
    ins_origin = (ins.transAxes + ax.transAxes.inverted()).transform((0.0, 0.0))
    assert ins_origin == pytest.approx([0.6, 0.6], abs=1e-5)
    ins_tr = (ins.transAxes + ax.transAxes.inverted()).transform((1.0, 1.0))
    assert ins_tr == pytest.approx([0.9, 0.9], abs=1e-5)

    # Axes corners match bottom-origin figure fractions
    left_pt, bot_pt, w_pt, h_pt, fw_pt, fh_pt, _ = _get_layout_metrics_pt(ax)
    ax_bl_fig = (ax.transAxes + fig.transFigure.inverted()).transform((0.0, 0.0))
    ax_tr_fig = (ax.transAxes + fig.transFigure.inverted()).transform((1.0, 1.0))
    assert ax_bl_fig == pytest.approx([left_pt / fw_pt, bot_pt / fh_pt], abs=1e-6)
    assert ax_tr_fig == pytest.approx(
        [(left_pt + w_pt) / fw_pt, (bot_pt + h_pt) / fh_pt], abs=1e-6
    )

    # fig.text with composite ax.transAxes + _Affine2D() lands at exact figure y
    fig.text(0.5, 0.9, "F", transform=ax.transAxes + _Affine2D())
    _assert_svg_and_png(fig)
    fig_ann = json.loads(fig._handle.to_json())["annotations"][-1]
    assert fig_ann["x"] == pytest.approx((left_pt + 0.5 * w_pt) / fw_pt, abs=1e-5)
    assert fig_ann["y"] == pytest.approx((bot_pt + 0.9 * h_pt) / fh_pt, abs=1e-5)


def test_f3_scatter_with_transforms_live_sync_and_no_autoscale_pollution() -> None:
    # 1. transAxes scatter added BEFORE plot must not pollute autoscale
    fig, ax = plt.subplots()
    ax.scatter([0.9], [0.9], color="#e45756", transform=ax.transAxes)
    ax.plot([100.0, 200.0], [100.0, 200.0])
    _assert_svg_and_png(fig)
    assert ax.get_xlim() == pytest.approx((95.0, 205.0))
    assert ax.get_ylim() == pytest.approx((95.0, 205.0))

    # Even near the margin edge (0.99), autoscale stays clean and still expands if later data arrives
    fig_edge, ax_edge = plt.subplots()
    ax_edge.scatter([0.99], [0.99], color="#e45756", transform=ax_edge.transAxes)
    ax_edge.plot([100.0, 200.0], [100.0, 200.0])
    fig_edge.to_svg()
    assert ax_edge.get_xlim() == pytest.approx((95.0, 205.0))
    ax_edge.plot([0.0, 500.0], [0.0, 500.0])
    fig_edge.to_svg()
    assert ax_edge.get_xlim() == pytest.approx((-25.0, 525.0))

    # 2. Late set_xlim / set_ylim and log scale keep scatter markers pinned
    fig2, ax2 = plt.subplots()
    ax2.plot([0.0, 10.0], [0.0, 10.0])
    ax2.scatter([0.5], [0.5], color="#4c78a8", transform=ax2.transAxes)
    ax2.set_xlim(100.0, 200.0)
    ax2.set_ylim(200.0, 400.0)
    _assert_svg_and_png(fig2)
    sc_series = [
        s["Scatter"]
        for s in json.loads(fig2._handle.to_json())["axes"][0]["series"]
        if "Scatter" in s
    ]
    assert sc_series[0]["x"] == pytest.approx([150.0])
    assert sc_series[0]["y"] == pytest.approx([300.0])

    # Log scale sync on scatter
    ax2.set_xscale("log")
    ax2.set_xlim(1.0, 1000.0)
    fig2.to_svg()
    sc_log = [
        s["Scatter"]
        for s in json.loads(fig2._handle.to_json())["axes"][0]["series"]
        if "Scatter" in s
    ]
    assert sc_log[0]["x"] == pytest.approx([10.0**1.5], rel=1e-4)


def test_f4_detached_snapshots_compose_and_check_sync_transforms() -> None:
    def _make_source() -> Figure:
        fig, ax = plt.subplots()
        ax.plot([0.0, 10.0], [0.0, 10.0])
        ax.add_patch(Rectangle((0.1, 0.1), 0.3, 0.2, transform=ax.transAxes))
        ax.plot([0.2, 0.8], [0.5, 0.5], transform=ax.transAxes)
        ax.scatter([0.5], [0.5], transform=ax.transAxes)
        ax.text(150.0, 0.5, "BL", transform=ax.get_xaxis_transform())
        ax.set_xlim(100.0, 200.0)
        ax.set_ylim(100.0, 200.0)
        return fig

    # Detached snapshot via _snapshot_flushed_handle()
    src = _make_source()
    snap = json.loads(src._snapshot_flushed_handle().to_json())["axes"][0]
    assert snap["patches"][0]["Polygon"]["points"][0] == pytest.approx([110.0, 110.0])
    assert snap["annotations"][0]["y"] == pytest.approx(150.0)
    snap_sc = [s["Scatter"] for s in snap["series"] if "Scatter" in s][0]
    assert snap_sc["x"] == pytest.approx([150.0])
    # Live source figure must remain unmutated & still sync to subsequent limit changes
    src.axes[0].set_xlim(200.0, 400.0)
    src.to_svg()
    live_ax = json.loads(src._handle.to_json())["axes"][0]
    assert live_ax["patches"][0]["Polygon"]["points"][0][0] == pytest.approx(220.0)

    # Compose (`|` and `/`)
    src_c = _make_source()
    other_fig, other_ax = plt.subplots()
    other_ax.plot([0.0, 1.0], [0.0, 1.0])
    for composed in (src_c | other_fig, src_c / other_fig):
        _assert_svg_and_png(composed)
        ca = json.loads(composed._handle.to_json())["axes"][0]
        assert ca["patches"][0]["Polygon"]["points"][0] == pytest.approx([110.0, 110.0])
        assert ca["annotations"][0]["y"] == pytest.approx(150.0)

    # check() and cvd_preview() run cleanly on unrendered source
    chk_src = _make_source()
    chk_src.check()
    prev = chk_src.cvd_preview()
    assert isinstance(prev, Figure)


def test_composite_cross_figure_validation() -> None:
    fig1, a1 = plt.subplots()
    fig2, a2 = plt.subplots()
    a1.plot([0.0, 1.0], [0.0, 1.0])
    a2.plot([0.0, 1.0], [0.0, 1.0])

    with pytest.raises(ValueError, match="different Figure"):
        a1.text(0.5, 0.5, "Bad", transform=a2.transAxes + a2.transData.inverted())
    with pytest.raises(ValueError, match="different Figure"):
        a1.text(
            0.5, 0.5, "Bad", transform=a2.transAxes + _Affine2D().translate(5.0, 5.0)
        )
    with pytest.raises(ValueError, match="different Figure"):
        a1.annotate("Bad", xy=(0.5, 0.5), xycoords=a2.transAxes + _Affine2D())
    with pytest.raises(ValueError, match="different Figure"):
        a1.add_patch(
            Rectangle((0.1, 0.1), 0.2, 0.2, transform=a2.transAxes + _Affine2D())
        )
    with pytest.raises(ValueError, match="different Figure"):
        fig1.text(0.5, 0.5, "Bad", transform=fig2.transFigure + _Affine2D())
    with pytest.raises(ValueError, match="different Figure"):
        a1.inset_axes([0.5, 0.5, 0.3, 0.3], transform=a2.transAxes + _Affine2D())
