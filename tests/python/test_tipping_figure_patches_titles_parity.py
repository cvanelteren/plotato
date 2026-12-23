"""Regression tests for the Matplotlib/UltraPlot parity fixes and Round 2 QA invariants.

Covers:
1. ``plt.figure()`` + ``fig.add_axes(...)`` (true figure-fraction coordinates via native Rust
   ``bounds_in_figure=True`` with zero host overhang, zero drift across repeated renders,
   resizes, suptitles, ``subplots_adjust``, auto-sizing, and ``plt.compose`` / ``|``).
2. ``fig.clear()``, ``ax.cla()``, and ``fig.delaxes(...)`` lifecycle safety (monotonic non-recycled
   axes IDs, synchronized public/private registries, preserved independent figure overlays when
   unrelated subplots are deleted, cleared figure annotations).
3. ``ax.axis("off")`` / ``ax.axis("on")`` / ``ax.set_frame_on(False|True)`` preserving user
   customizations (spines, grid, minor ticks, ticks/labels, facecolor), hiding ``xlabel``/``ylabel``
   on ``axis("off")`` while keeping titles, idempotency, and ``frameon=False, facecolor="red"``.
4. ``ax.set_axisbelow(True | "line" | False)`` strict validation and real rendering order across
   SVG, PDF, CPU PNG, and WGPU.
5. ``matplotlib.patches.*`` in ``ax.add_patch(...)`` (unset transform, explicit transforms,
   ``Rectangle`` vs ``Ellipse`` dispatch, ``rotation_point="center"``, non-square ``Arc`` polar
   angles, single-alpha RGBA) and ``FancyArrowPatch`` (straight & curved distinct head fill and
   open vs filled arrowstyles across Plotato and Matplotlib).
6. ``fig.patches`` / ``fig.add_patch()`` / ``fig.add_artist()`` (deduplication, bare-figure Text
   implicit-canvas suppression, ``compose()`` preservation) and ``fig.subplots_adjust(...)``
   (partial calls, figure resizes, ``fig.get_size_inches()``).
7. Independent ``left`` / ``center`` / ``right`` title slots via ``ax.set_title(..., loc=...)``
   and ``ax.get_title(loc=...)`` across grid, narrow, inset, and ``add_axes`` subplots.
"""

from __future__ import annotations

import io
import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import matplotlib.lines as mlines
import matplotlib.patches as mpatches
import matplotlib.text as mtext
import matplotlib.transforms as mtransforms
import numpy as np
import pytest
from PIL import Image

import plotato as plt
from plotato.patches import (
    FancyArrowPatch,
    Line2D,
    Rectangle,
)


def _render_svg_pdf_png(
    fig: plt.Figure, dpi: float = 120.0
) -> tuple[str, bytes, np.ndarray]:
    svg = fig.to_svg()
    assert svg.startswith("<svg") and "</svg>" in svg
    pdf = fig.to_pdf()
    assert pdf.startswith(b"%PDF-") and len(pdf) > 300
    png = fig.to_png(dpi=dpi, backend="cpu")
    assert png.startswith(b"\x89PNG\r\n\x1a\n")
    img = np.asarray(Image.open(io.BytesIO(png)).convert("RGBA"))
    assert img.ndim == 3 and img.shape[2] == 4
    return svg, pdf, img


def _layout_entry(layout: dict, axes_id: int) -> dict:
    def _walk(entry: dict) -> dict | None:
        if int(entry.get("axes_id", -1)) == axes_id:
            return entry
        for ins in entry.get("insets") or ():
            found = _walk(ins["axes"])
            if found is not None:
                return found
        for pan in entry.get("panels") or ():
            found = _walk(pan["axes"])
            if found is not None:
                return found
        return None

    for a in layout.get("axes") or ():
        found = _walk(a)
        if found is not None:
            return found
    raise AssertionError(f"axes_id {axes_id} not found in layout")


# ---------------------------------------------------------------------------
# 1. Native figure-relative overlays, zero overhang, zero drift, compose
# ---------------------------------------------------------------------------


class TestFigureOverlaysNoCollapseOrDrift:
    def test_figure_add_axes_true_figure_fraction_and_no_phantom_canvas(self) -> None:
        fig = plt.figure(figsize=(8.0, 4.0), facecolor="#eef3f8")
        ax1 = fig.add_axes([0.10, 0.15, 0.35, 0.70])
        ax2 = fig.add_axes([0.55, 0.15, 0.35, 0.70])
        ax1.plot([0, 1, 2], [0, 1, 0.5], color="#d62728", lw=2.0)
        ax2.plot([0, 1, 2], [1, 0.2, 0.9], color="#1f77b4", lw=2.0)

        assert fig.axes == [ax1, ax2]
        assert fig.get_axes() == [ax1, ax2]

        spec = json.loads(fig.to_json())
        base_cfg = spec["axes"][0]["config"]
        assert base_cfg["axis_on"] is False
        assert spec["axes"][0]["insets"][0]["bounds_in_figure"] is True
        assert spec["axes"][0]["insets"][0]["indicate_zoom"] is False
        assert spec["axes"][0]["insets"][1]["bounds_in_figure"] is True
        assert spec["axes"][0]["insets"][1]["indicate_zoom"] is False

        _svg, _pdf, img = _render_svg_pdf_png(fig, dpi=120.0)
        layout = json.loads(fig._handle.layout_json())
        fw = float(layout["figure_width_pt"])
        fh = float(layout["figure_height_pt"])

        pb1 = _layout_entry(layout, ax1._id)["plot_box"]
        pb2 = _layout_entry(layout, ax2._id)["plot_box"]
        assert pb1["x"] == pytest.approx(0.10 * fw, abs=1e-4)
        assert pb1["width"] == pytest.approx(0.35 * fw, abs=1e-4)
        assert pb1["y"] == pytest.approx((1.0 - 0.15 - 0.70) * fh, abs=1e-4)
        assert pb1["height"] == pytest.approx(0.70 * fh, abs=1e-4)
        assert pb2["x"] == pytest.approx(0.55 * fw, abs=1e-4)
        assert pb2["width"] == pytest.approx(0.35 * fw, abs=1e-4)

        # Clean figure background (#eef3f8 = 238,243,248) in the gap between overlays
        h_px, w_px, _ = img.shape
        gap_patch = img[
            int(0.45 * h_px) : int(0.55 * h_px),
            int(0.49 * w_px) : int(0.51 * w_px),
            :3,
        ]
        assert np.all(np.abs(gap_patch.astype(int) - np.array([238, 243, 248])) <= 3)

    def test_fig_border_and_add_axes_do_not_shrink_subplots_or_inflate_compose(
        self,
    ) -> None:
        # Control 1x2 figure without overlay
        ctrl, c_axs = plt.subplots(1, 2, figsize=(6.0, 3.0))
        for a in c_axs:
            a.plot([0, 1], [0, 1])
        ctrl_boxes = [
            a["plot_box"] for a in json.loads(ctrl._handle.layout_json())["axes"]
        ]

        # Same 1x2 figure WITH full-figure border patch
        fig, axs = plt.subplots(1, 2, figsize=(6.0, 3.0))
        for a in axs:
            a.plot([0, 1], [0, 1])
        border = mpatches.Rectangle(
            (0.02, 0.02), 0.96, 0.96, ec="red", fc="none", lw=2.0
        )
        fig.add_patch(border)

        # Repeated renders MUST NOT shrink plot boxes or drift at all!
        for _ in range(4):
            _render_svg_pdf_png(fig, dpi=100.0)
            cur_boxes = [
                a["plot_box"] for a in json.loads(fig._handle.layout_json())["axes"]
            ]
            for cb, ref in zip(cur_boxes, ctrl_boxes):
                assert cb["width"] == pytest.approx(ref["width"], abs=1e-4)
                assert cb["height"] == pytest.approx(ref["height"], abs=1e-4)
                assert cb["x"] == pytest.approx(ref["x"], abs=1e-4)
                assert cb["y"] == pytest.approx(ref["y"], abs=1e-4)

        # Composition MUST stay identical in canvas size to control (no 8,854 pt blowup!)
        right_ctrl, _ = plt.subplots(figsize=(6.0, 3.0))
        right_fig, _ = plt.subplots(figsize=(6.0, 3.0))
        ctrl_comp_lay = json.loads((ctrl | right_ctrl)._handle.layout_json())
        fig_comp_lay = json.loads((fig | right_fig)._handle.layout_json())
        assert fig_comp_lay["figure_width_pt"] == pytest.approx(
            ctrl_comp_lay["figure_width_pt"], abs=0.5
        )
        assert fig_comp_lay["figure_height_pt"] == pytest.approx(
            ctrl_comp_lay["figure_height_pt"], abs=0.5
        )

        # Positioned add_axes on 1x2 grid must also preserve host plot boxes
        fig2, axs2 = plt.subplots(1, 2, figsize=(6.0, 3.0))
        for a in axs2:
            a.plot([0, 1], [0, 1])
        ov = fig2.add_axes([0.59, 0.18, 0.27, 0.54])
        ov.set_facecolor("red")
        fig2.to_svg()
        lay2 = json.loads(fig2._handle.layout_json())
        assert lay2["axes"][0]["plot_box"]["width"] == pytest.approx(
            ctrl_boxes[0]["width"], abs=1e-4
        )
        ov_pb = _layout_entry(lay2, ov._id)["plot_box"]
        assert ov_pb["x"] == pytest.approx(0.59 * 6.0 * 72.0, abs=1e-3)
        assert ov_pb["width"] == pytest.approx(0.27 * 6.0 * 72.0, abs=1e-3)

    @pytest.mark.parametrize(
        "rect",
        [[0.0, 0.0, 1.0, 1.0], [0.02, 0.02, 0.96, 0.96], [0.12, 0.15, 0.76, 0.65]],
    )
    def test_add_axes_exact_across_edge_rects_suptitle_resize_and_repeats(
        self, rect: list[float]
    ) -> None:
        fig = plt.figure(figsize=(6.0, 4.0), facecolor="#abcdee")
        ax = fig.add_axes(rect)
        ax.set_facecolor("#ff0000")
        fig.set_size_inches(9.0, 4.5)
        fig.suptitle("Header")
        fig.subplots_adjust(left=0.18, top=0.75)

        w_pt, h_pt = 9.0 * 72.0, 4.5 * 72.0
        expected = np.array(
            [
                rect[0] * w_pt,
                (1.0 - rect[1] - rect[3]) * h_pt,
                rect[2] * w_pt,
                rect[3] * h_pt,
            ]
        )
        for _ in range(4):
            svg = fig.to_svg()
            red_rect = next(
                el.attrib
                for el in ET.fromstring(svg).iter()
                if el.attrib.get("fill") == "#ff0000"
            )
            actual = np.array(
                [float(red_rect[k]) for k in ("x", "y", "width", "height")]
            )
            assert np.max(np.abs(actual - expected)) < 0.05

    def test_auto_sized_figure_with_border_does_not_grow_across_renders(self) -> None:
        fig, ax = plt.subplots()
        ax.plot([0, 1], [0, 1])
        fig.add_patch(mpatches.Rectangle((0.02, 0.02), 0.96, 0.96, ec="red", fc="none"))
        dims = []
        for _ in range(6):
            fig.to_svg()
            lay = json.loads(fig._handle.layout_json())
            dims.append((lay["figure_width_pt"], lay["figure_height_pt"]))
        for w, h in dims[1:]:
            assert w == pytest.approx(dims[0][0], abs=1e-6)
            assert h == pytest.approx(dims[0][1], abs=1e-6)


# ---------------------------------------------------------------------------
# 2. clear(), cla(), delaxes() lifecycle & monotonic ID safety
# ---------------------------------------------------------------------------


class TestLifecycleClearClaDelaxes:
    def test_clear_bare_figure_hides_canvas_and_prevents_stale_wrapper_aliasing(
        self,
    ) -> None:
        fig = plt.figure(figsize=(5.0, 3.0))
        old = fig.add_axes([0.1, 0.1, 0.5, 0.5])
        old_id = old._id
        fig.clear()

        assert fig.axes == []
        assert fig._handle.all_axes_ids() == [0]
        assert fig.to_svg().count("<line ") == 0

        new = fig.add_axes([0.2, 0.2, 0.4, 0.4])
        assert new._id != old_id, "Deleted axes ID must never be recycled"
        new.set_facecolor("#ff0000")
        assert fig.axes == [new]
        assert "#ff0000" in fig.to_svg()

        # Stale `old` wrapper cannot silently hide `new`
        with pytest.raises(ValueError, match="unknown axes id"):
            old.set_axis_off()
        assert "#ff0000" in fig.to_svg()

    def test_delaxes_and_cla_preserve_independent_figure_overlays(self) -> None:
        # Deleting first subplot keeps add_axes & fig.patches alive
        fig, axs = plt.subplots(1, 2, figsize=(6.0, 3.0))
        base, other = axs[0], axs[1]
        ov = fig.add_axes([0.17, 0.23, 0.26, 0.46])
        ov.set_facecolor("#ff0000")
        fig.add_patch(mpatches.Rectangle((0.04, 0.92), 0.9, 0.05, fc="#0000ff"))

        fig.delaxes(base)
        assert other in fig.axes and ov in fig.axes and base not in fig.axes
        svg_after = fig.to_svg()
        assert "#ff0000" in svg_after and "#0000ff" in svg_after

        # Deleting the second subplot (host of fig.patches) keeps add_axes alive on host0
        fig2, axs2 = plt.subplots(1, 2, figsize=(6.0, 3.0))
        ov2 = fig2.add_axes([0.17, 0.23, 0.26, 0.46])
        ov2.set_facecolor("#ff0000")
        fig2.add_patch(mpatches.Rectangle((0.04, 0.92), 0.9, 0.05, fc="#0000ff"))
        fig2.delaxes(axs2[1])
        assert axs2[0] in fig2.axes and ov2 in fig2.axes
        svg2 = fig2.to_svg()
        assert "#ff0000" in svg2 and "#0000ff" in svg2

        # base.cla() does NOT delete independent figure overlays or leave stale fig.axes
        fig3, axs3 = plt.subplots(1, 2, figsize=(6.0, 3.0))
        ov3 = fig3.add_axes([0.17, 0.23, 0.26, 0.46])
        ov3.set_facecolor("#ff0000")
        axs3[0].cla()
        assert ov3 in fig3.axes
        assert "#ff0000" in fig3.to_svg()

        # cla() resets axis_on, frame_on, and facecolor on the cleared axes
        fig4, ax4 = plt.subplots(figsize=(4.0, 3.0))
        ax4.set_facecolor("red")
        ax4.set_axis_off()
        ax4.cla()
        assert ax4.get_frame_on() is True
        assert ax4._axis_on is True
        assert ax4._facecolor is None


# ---------------------------------------------------------------------------
# 3. axis("off") / axis("on") / set_frame_on customization preservation
# ---------------------------------------------------------------------------


class TestAxisAndFrameVisibility:
    @pytest.mark.parametrize("kind", ["grid", "add", "inset"])
    def test_axis_and_frame_toggles_preserve_customizations_and_hide_labels(
        self, kind: str
    ) -> None:
        if kind == "grid":
            fig, ax = plt.subplots(figsize=(4.0, 3.0), facecolor="#abcdee")
        elif kind == "add":
            fig = plt.figure(figsize=(4.0, 3.0), facecolor="#abcdee")
            ax = fig.add_axes([0.15, 0.18, 0.72, 0.66])
        else:
            fig, base = plt.subplots(figsize=(4.0, 3.0), facecolor="#abcdee")
            base.axis("off")
            ax = base.inset_axes([0.15, 0.18, 0.72, 0.66], zoom=False)

        ax.format(
            xlim=(0, 1),
            ylim=(0, 1),
            spines=["left", "bottom"],
            grid=False,
            xtickminor=True,
            xlabel="HIDDENX",
            ylabel="HIDDENY",
            title="VISIBLE",
        )
        ax.set_facecolor("#ff0000")
        ax.set_xticks([0.2, 0.7], ["low", "high"])
        ax.plot([0.3, 0.7], [0.3, 0.7], color="#0000ff", lw=3.0)

        # axis("off") hides bg, spines, ticks, xlabel, ylabel — keeps title & blue line
        ax.axis("off")
        svg_off, _pdf_off, img_off = _render_svg_pdf_png(fig, dpi=100.0)
        assert "#ff0000" not in svg_off
        assert "HIDDENX" not in svg_off and "HIDDENY" not in svg_off
        assert "VISIBLE" in svg_off
        assert "low" not in svg_off and "high" not in svg_off
        assert "#0000ff" in svg_off
        assert img_off.shape[0] > 50

        # axis("on") restores EVERY customization verbatim (including idempotent repeat calls!)
        ax.axis("on")
        ax.axis("on")
        svg_on = fig.to_svg()
        assert "#ff0000" in svg_on
        assert "HIDDENX" in svg_on and "HIDDENY" in svg_on and "VISIBLE" in svg_on
        assert "low" in svg_on and "high" in svg_on
        assert np.allclose(ax.get_xticks(), [0.2, 0.7])
        spec_on = json.loads(fig.to_json())
        ax_cfg = (
            spec_on["axes"][0]["config"]
            if kind == "grid"
            else spec_on["axes"][0]["insets"][0]["axes"]["config"]
        )
        assert ax_cfg["spines"] == {
            "left": True,
            "right": False,
            "top": False,
            "bottom": True,
        }
        assert ax_cfg["grid_x"] is False
        assert ax_cfg["minor_ticks_x"] is True
        assert ax_cfg["xticks"] == [0.2, 0.7]
        assert ax_cfg["xticklabels"] == ["low", "high"]

        # set_frame_on(False) -> axis("off") -> axis("on") keeps frame_on=False!
        ax.set_frame_on(False)
        assert ax.get_frame_on() is False
        assert "#ff0000" not in fig.to_svg()
        ax.axis("off")
        ax.axis("on")
        assert ax.get_frame_on() is False
        assert "#ff0000" not in fig.to_svg()
        # Restoring frame_on=True brings red facecolor back cleanly, and repeat call is idempotent
        ax.set_frame_on(True)
        ax.set_frame_on(True)
        assert "#ff0000" in fig.to_svg()

    def test_add_axes_frameon_false_with_facecolor_stays_hidden(self) -> None:
        fig = plt.figure(figsize=(5.0, 3.0))
        ax = fig.add_axes([0.2, 0.2, 0.6, 0.6], frameon=False, facecolor="#ff0000")
        assert ax.get_frame_on() is False
        assert "#ff0000" not in fig.to_svg()
        ax.set_frame_on(True)
        assert "#ff0000" in fig.to_svg()


# ---------------------------------------------------------------------------
# 4. ax.set_axisbelow(True | "line" | False) real rendering + strict validation
# ---------------------------------------------------------------------------


class TestAxisBelowRenderingAndValidation:
    def test_axisbelow_three_distinct_layers_across_backends_and_strict_validation(
        self,
    ) -> None:
        fig, ax = plt.subplots(figsize=(4.0, 3.0))
        ax.format(xlim=(0, 1), ylim=(0, 1), grid=True, xticks=[0.5], yticks=[0.5])
        ax.add_patch(mpatches.Rectangle((0.2, 0.2), 0.6, 0.6, fc="#ff0000", ec="none"))
        ax.plot([0.1, 0.9], [0.35, 0.35], color="#0000ff", lw=10.0, zorder=2)

        assert ax.get_axisbelow() is True
        svgs = {}
        pngs = {}
        for mode in (True, "line", False):
            assert ax.set_axisbelow(mode) is ax
            assert ax.get_axisbelow() == mode
            svg, _pdf, img = _render_svg_pdf_png(fig, dpi=120.0)
            svgs[mode] = svg
            pngs[mode] = img

        # All 3 SVG documents and CPU PNG rasters must be pairwise distinct!
        assert len(set(svgs.values())) == 3
        assert int(np.sum(pngs[True] != pngs["line"])) > 20
        assert int(np.sum(pngs["line"] != pngs[False])) > 20
        assert int(np.sum(pngs[True] != pngs[False])) > 20

        # Strict validation rejects non-bool/invalid values matching Matplotlib
        for bad in (12, None, [], {}, "bad", "above"):
            with pytest.raises(ValueError, match="axisbelow"):
                ax.set_axisbelow(bad)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 5. matplotlib.patches.*, rotated center Rect, non-square Arc, single-alpha,
#    and straight + curved FancyArrowPatch head fill & open vs filled styles
# ---------------------------------------------------------------------------


class TestMatplotlibPatchesAndFancyArrow:
    def test_all_matplotlib_patches_and_rect_center_rotation_and_nonsquare_arc_and_alpha(
        self,
    ) -> None:
        fig, ax = plt.subplots(figsize=(7.0, 4.5))
        ax.format(xlim=(0.0, 10.0), ylim=(0.0, 6.0))

        rect = mpatches.Rectangle(
            (0.5, 0.5), 2.0, 1.5, fc="#e41a1c", ec="#222222", lw=1.2
        )
        rect_rot_center = mpatches.Rectangle(
            (3.0, 2.5),
            2.0,
            1.0,
            angle=31.0,
            rotation_point="center",
            fc="#377eb8",
            ec="#111111",
        )
        arc_ns = mpatches.Arc(
            (7.5, 3.0), 3.2, 1.9, theta1=0.0, theta2=150.0, ec="#4daf4a", lw=2.0
        )
        fbox = mpatches.FancyBboxPatch(
            (3.2, 0.6),
            1.8,
            1.2,
            boxstyle="round,pad=0.1,rounding_size=0.2",
            fc="#984ea3",
            ec="#111111",
        )
        circ = mpatches.Circle((6.5, 1.2), 0.6, fc="#ff7f00", ec="#111111")
        ell = mpatches.Ellipse(
            (8.5, 1.2), 1.6, 0.9, angle=20.0, fc="#a65628", ec="#111111"
        )
        poly = mpatches.Polygon(
            [(0.5, 3.2), (2.2, 3.2), (1.35, 4.8)],
            closed=True,
            fc="#f781bf",
            ec="#111111",
        )
        wedge = mpatches.Wedge((1.3, 5.2), 0.6, 30.0, 210.0, fc="#999999", ec="#111111")
        rpoly = mpatches.RegularPolygon(
            (8.6, 4.8), 6, radius=0.6, fc="#66c2a5", ec="#111111"
        )

        for p in (rect, rect_rot_center, arc_ns, fbox, circ, ell, poly, wedge, rpoly):
            ax.add_patch(p)

        spec = json.loads(fig.to_json())
        patches = spec["axes"][0]["patches"]
        # First patch is native Rect (not Ellipse)
        assert "Rect" in patches[0]
        assert patches[0]["Rect"]["x"] == pytest.approx(0.5, abs=1e-6)
        assert patches[0]["Rect"]["width"] == pytest.approx(2.0, abs=1e-6)

        # Second patch (rotation_point="center") matches exact Matplotlib corners!
        rot_pts = np.asarray(patches[1]["Polygon"]["points"])
        expected_corners = np.asarray(rect_rot_center.get_corners(), dtype=np.float64)
        assert np.allclose(rot_pts, expected_corners, atol=1e-5)

        # Non-square Arc endpoint at polar angle 150° must satisfy atan2(dy, dx) == 150°!
        arc_line = spec["axes"][0]["series"][0]["Line"]
        end_dx = arc_line["x"][-1] - 7.5
        end_dy = arc_line["y"][-1] - 3.0
        end_deg = np.degrees(np.arctan2(end_dy, end_dx))
        assert end_deg == pytest.approx(150.0, abs=0.2)

        _render_svg_pdf_png(fig, dpi=120.0)

        # Single-alpha check: 50% red Matplotlib rectangle over white -> RGB ~(255, 128, 128) (NOT 191!)
        fig_a = plt.figure(figsize=(4.0, 3.0), facecolor="#ffffff")
        r_alpha = mpatches.Rectangle(
            (0.2, 0.2), 0.6, 0.6, fc="red", ec="none", alpha=0.5
        )
        fig_a.add_patch(r_alpha)
        _, _, img_a = _render_svg_pdf_png(fig_a, dpi=120.0)
        center_rgb = img_a[img_a.shape[0] // 2, img_a.shape[1] // 2, :3]
        assert int(center_rgb[0]) >= 252
        assert 120 <= int(center_rgb[1]) <= 136, f"Double-alpha detected: {center_rgb}"
        assert 120 <= int(center_rgb[2]) <= 136, f"Double-alpha detected: {center_rgb}"

    def test_matplotlib_patch_explicit_transforms_and_line2d(self) -> None:
        fig, ax = plt.subplots(figsize=(5.0, 3.5))
        ax.format(xlim=(0.0, 100.0), ylim=(0.0, 50.0))

        ax.add_patch(
            mpatches.Rectangle(
                (0.5, 0.5), 0.4, 0.4, fc="#1f77b4", transform=ax.transAxes
            )
        )
        ax.add_patch(
            mpatches.FancyBboxPatch(
                (0.15, 0.20),
                0.2,
                0.2,
                boxstyle="round,pad=0.01",
                fc="#2ca02c",
                transform=fig.transFigure,
            )
        )
        ax.add_patch(
            mpatches.Rectangle(
                (10.0, 5.0),
                20.0,
                10.0,
                fc="#d62728",
                transform=mtransforms.IdentityTransform(),
            )
        )
        ax.add_line(mlines.Line2D([10.0, 90.0], [10.0, 40.0], color="#9467bd", lw=2.0))

        svg, _pdf, _img = _render_svg_pdf_png(fig, dpi=100.0)
        spec = json.loads(fig.to_json())
        pts_axes = np.asarray(spec["axes"][0]["patches"][0]["Polygon"]["points"])
        assert pts_axes[:, 0].min() == pytest.approx(50.0, abs=0.5)
        assert pts_axes[:, 0].max() == pytest.approx(90.0, abs=0.5)
        assert spec["axes"][0]["patches"][2]["Rect"]["x"] == pytest.approx(
            10.0, abs=1e-6
        )
        assert "#9467bd" in svg

    @pytest.mark.parametrize("cls", [FancyArrowPatch, mpatches.FancyArrowPatch])
    @pytest.mark.parametrize("rad", [0.0, 0.18])
    def test_fancy_arrow_straight_and_curved_head_fill_and_open_vs_filled(
        self, cls: type, rad: float
    ) -> None:
        fig, ax = plt.subplots(figsize=(5.0, 4.0))
        ax.format(xlim=(0.0, 1.0), ylim=(0.0, 1.0), grid=False)
        styles = ["->", "-|>", "<->", "<|-|>", "fancy", "simple"]
        for i, style in enumerate(styles):
            y = 0.85 - i * 0.14
            ax.add_patch(
                cls(
                    (0.2, y),
                    (0.8, y),
                    arrowstyle=style,
                    connectionstyle=f"arc3,rad={rad}",
                    mutation_scale=20,
                    facecolor="#ff0000",
                    edgecolor="#0000ff",
                    lw=2.0,
                )
            )
        svg, _pdf, img = _render_svg_pdf_png(fig, dpi=120.0)
        assert "#0000ff" in svg
        assert "#ff0000" in svg
        # Filled styles (-|>, <|-|>, fancy, simple) emit red filled polygons; open (->, <->) do NOT!
        red_polys = re.findall(r'<polygon[^>]*fill="#ff0000"', svg)
        # -|> (1) + <|-|> (2) + fancy (1) + simple (1) = 5 filled red head polygons!
        assert len(red_polys) == 5, (
            f"Expected 5 filled red heads for {cls.__name__} rad={rad}, got {len(red_polys)}"
        )
        red_px = np.sum((img[..., 0] > 200) & (img[..., 1] < 60) & (img[..., 2] < 60))
        blue_px = np.sum((img[..., 2] > 200) & (img[..., 0] < 60) & (img[..., 1] < 60))
        assert red_px > 60 and blue_px > 100


# ---------------------------------------------------------------------------
# 6. fig.add_patch / fig.add_artist dedup & bare Text + subplots_adjust
# ---------------------------------------------------------------------------


class TestFigArtistsDedupAndSubplotsAdjust:
    def test_fig_add_artist_dedup_bare_text_and_clear(self, tmp_path: Path) -> None:
        # Bare figure + Text suppresses implicit canvas AND clears cleanly on fig.clear()
        fig = plt.figure(figsize=(4.0, 3.0))
        txt = mtext.Text(0.5, 0.5, "MARK", color="#ff0000")
        fig.add_artist(txt)
        assert fig.axes == []
        svg_t = fig.to_svg()
        assert svg_t.count("<line ") == 0
        assert "MARK" in svg_t
        assert "#ff0000" in svg_t
        fig.clear()
        assert len(fig.artists) == 0
        assert "MARK" not in fig.to_svg()

        # Re-adding the exact same patch or line object MUST NOT duplicate ink!
        fig2 = plt.figure(figsize=(4.0, 3.0))
        rect = mpatches.Rectangle((0.2, 0.3), 0.4, 0.2, fc="#ff0000", alpha=0.5)
        fig2.add_patch(rect)
        fig2.add_patch(rect)
        assert len(fig2.patches) == 1
        assert fig2.to_svg().count("#ff0000") == 1

        line = Line2D([0.2, 0.6], [0.4, 0.4], color="#0000ff", lw=3.0)
        fig2.add_artist(line)
        fig2.add_artist(line)
        assert len(fig2.lines) == 1
        assert fig2.to_svg().count("#0000ff") == 1

        # Save check
        out_svg = tmp_path / "dedup.svg"
        fig2.save(out_svg)
        assert out_svg.exists()

    def test_subplots_adjust_partial_calls_resize_and_get_size_inches(self) -> None:
        fig, axs = plt.subplots(2, 2, figsize=(6.0, 4.0))
        assert fig.get_size_inches() == pytest.approx((6.0, 4.0), abs=1e-3)
        for ax in axs.flat:
            ax.format(xticks=[], yticks=[], spines="none")

        fig.subplots_adjust(
            left=0.12, bottom=0.15, right=0.92, top=0.90, wspace=0.30, hspace=0.40
        )

        def _measure_w_h() -> tuple[float, float, float, float]:
            lay = json.loads(fig._handle.layout_json())
            fw, fh = lay["figure_width_pt"], lay["figure_height_pt"]
            b, c, d, _ = [a["plot_box"] for a in lay["axes"]]
            ws = (c["x"] - b["x"]) / b["width"] - 1.0
            hs = (d["y"] - b["y"]) / b["height"] - 1.0
            return b["x"] / fw, 1.0 - b["y"] / fh, ws, hs

        l0, t0, ws0, hs0 = _measure_w_h()
        assert l0 == pytest.approx(0.12, abs=0.01)
        assert t0 == pytest.approx(0.90, abs=0.01)
        assert ws0 == pytest.approx(0.30, abs=0.01)
        assert hs0 == pytest.approx(0.40, abs=0.01)

        # Partial update MUST recompute wspace/hspace with the new margins!
        fig.subplots_adjust(left=0.30, top=0.70)
        l1, t1, ws1, hs1 = _measure_w_h()
        assert l1 == pytest.approx(0.30, abs=0.01)
        assert t1 == pytest.approx(0.70, abs=0.01)
        assert ws1 == pytest.approx(0.30, abs=0.01)
        assert hs1 == pytest.approx(0.40, abs=0.01)

        # Resizing MUST preserve all 6 Matplotlib fractions!
        fig.set_size_inches(9.0, 6.0)
        assert fig.get_size_inches() == pytest.approx((9.0, 6.0), abs=1e-3)
        l2, t2, ws2, hs2 = _measure_w_h()
        assert l2 == pytest.approx(0.30, abs=0.01)
        assert t2 == pytest.approx(0.70, abs=0.01)
        assert ws2 == pytest.approx(0.30, abs=0.01)
        assert hs2 == pytest.approx(0.40, abs=0.01)

        # Validation errors
        with pytest.raises(ValueError, match="left.*right"):
            fig.subplots_adjust(left=0.8, right=0.2)
        with pytest.raises(ValueError, match="bottom.*top"):
            fig.subplots_adjust(bottom=0.9, top=0.3)
        with pytest.raises(ValueError, match="wspace"):
            fig.subplots_adjust(wspace=-0.1)
        with pytest.raises(ValueError, match="hspace"):
            fig.subplots_adjust(hspace=float("nan"))


# ---------------------------------------------------------------------------
# 7. Independent left / center / right title slots across grid, inset, add_axes
# ---------------------------------------------------------------------------


class TestIndependentTitleSlots:
    @pytest.mark.parametrize("mode", ["grid", "add_axes", "inset"])
    def test_independent_left_center_right_title_slots_no_overlap(
        self, mode: str
    ) -> None:
        fig, base = plt.subplots(figsize=(5.5, 3.2))
        if mode == "add_axes":
            ax = fig.add_axes([0.12, 0.15, 0.65, 0.60])
        elif mode == "inset":
            ax = base.inset_axes([0.12, 0.15, 0.65, 0.60], zoom=False)
        else:
            ax = base
        ax.plot([0, 1], [0, 1])

        # Setting right then center must keep BOTH independent, with center using middle anchor!
        ax.set_title("Right", loc="right")
        ax.set_title("Center")
        assert ax.get_title("right") == "Right"
        assert ax.get_title("center") == "Center"
        assert ax.get_title() == "Center"
        svg1 = fig.to_svg()
        assert re.search(r'<text[^>]*text-anchor="middle"[^>]*>Center</text>', svg1)
        assert re.search(r'<text[^>]*text-anchor="end"[^>]*>Right</text>', svg1)

        # format(ltitle="Extra") followed by set_title("Main", loc="left") replaces ltitle cleanly
        ax.format(ltitle="Extra")
        ax.set_title("Main", loc="left")
        assert ax.get_title("left") == "Main"
        svg2, _pdf2, _img2 = _render_svg_pdf_png(fig, dpi=100.0)
        assert "Extra" not in svg2
        assert re.search(r'<text[^>]*text-anchor="start"[^>]*>Main</text>', svg2)
        assert "Center" in svg2 and "Right" in svg2

        lay = json.loads(fig._handle.layout_json())
        al = _layout_entry(lay, ax._id)
        pb = al["plot_box"]
        by_text = {t["text"]: t for t in al["extra_titles"]}
        assert by_text["Main"]["x"] == pytest.approx(pb["x"], abs=0.5)
        assert by_text["Main"]["align"] == "Left"
        assert by_text["Right"]["x"] == pytest.approx(pb["x"] + pb["width"], abs=0.5)
        assert by_text["Right"]["align"] == "Right"
        assert al["title"]["x"] == pytest.approx(pb["x"] + 0.5 * pb["width"], abs=0.5)
        assert al["title"]["align"] == "Center"

    def test_narrow_grid_subplots_left_titles_with_abc_and_mathtext(self) -> None:
        fig, axs = plt.subplots(1, 5, figsize=(7.5, 2.2))
        titles = ["Panel 1", r"Gain ($\chi$)", "Signal $x_t$", "Step 4", "End"]
        for ax, t in zip(axs, titles):
            ax.plot([0, 1], [0, 1])
            ax.set_title(t, loc="left")
            assert ax.get_title(loc="left") == t

        _render_svg_pdf_png(fig, dpi=120.0)
        layout = json.loads(fig._handle.layout_json())
        for idx, ax_lay in enumerate(layout["axes"]):
            assert len(ax_lay["extra_titles"]) == 1
            lt = ax_lay["extra_titles"][0]
            assert lt["align"] == "Left"
            assert lt["x"] == pytest.approx(ax_lay["plot_box"]["x"], abs=0.5), (
                f"Narrow subplot {idx} left title shifted off plot_box.x"
            )

        fig_abc, axs_abc = plt.subplots(1, 4, figsize=(6.4, 2.2), abc="a.")
        for idx, ax in enumerate(axs_abc):
            ax.plot([0, 1], [0, 1])
            ax.set_title(f"Narrow {idx + 1}", loc="left")
        _render_svg_pdf_png(fig_abc, dpi=120.0)
        lay_abc = json.loads(fig_abc._handle.layout_json())
        for ax_lay in lay_abc["axes"]:
            lt = ax_lay["extra_titles"][0]
            assert lt["align"] == "Left"
            assert lt["x"] > ax_lay["plot_box"]["x"] + 5.0

    def test_inset_axes_preserves_ultraplot_zoom_default_true(self) -> None:
        fig, ax = plt.subplots(figsize=(5.0, 3.5))
        ax.plot([0, 1, 2], [0, 1, 4])
        ins = ax.inset_axes([0.55, 0.55, 0.4, 0.4])
        ins.plot([0, 1, 2], [0, 1, 4])
        ins.set_title("Zoom", loc="left")
        spec = json.loads(fig.to_json())
        assert spec["axes"][0]["insets"][0]["indicate_zoom"] is True
        layout = json.loads(fig._handle.layout_json())
        ins_lay = _layout_entry(layout, ins._id)
        assert ins_lay["extra_titles"][0]["x"] == pytest.approx(
            ins_lay["plot_box"]["x"], abs=0.5
        )
        _render_svg_pdf_png(fig, dpi=100.0)


# ---------------------------------------------------------------------------
# 8. Round 2 QA regressions: draw order, compose remapping, last-host delaxes,
#    from_json/apply_patch reconciliation, non-reordering axisbelow + rc,
#    and one-sided subplots_adjust margins
# ---------------------------------------------------------------------------


class TestRound2ParityRegressions:
    def test_figure_overlay_not_occluded_by_later_grid_subplot(self) -> None:
        fig, axs = plt.subplots(1, 2, figsize=(6.0, 3.0))
        axs_list = list(axs)
        overlay = fig.add_axes([0.59, 0.18, 0.27, 0.54])
        overlay.set_facecolor("#ff0000")
        overlay.plot([0, 1], [0, 1], color="#0000ff", lw=3.0)

        _svg, _pdf, img_before = _render_svg_pdf_png(fig, dpi=120.0)
        red_before = int(
            np.sum(
                (img_before[:, :, 0] > 235)
                & (img_before[:, :, 1] < 20)
                & (img_before[:, :, 2] < 20)
            )
        )
        assert red_before > 5000

        fig.delaxes(axs_list[0])
        _svg2, _pdf2, img_after = _render_svg_pdf_png(fig, dpi=120.0)
        red_after = int(
            np.sum(
                (img_after[:, :, 0] > 235)
                & (img_after[:, :, 1] < 20)
                & (img_after[:, :, 2] < 20)
            )
        )
        assert abs(red_after - red_before) <= 10

    def test_compose_remaps_figure_overlays_and_borders_into_child_rects(self) -> None:
        def _child(color: str) -> plt.Figure:
            f = plt.figure(figsize=(3.0, 3.0))
            ov = f.add_axes([0.1, 0.1, 0.8, 0.8])
            ov.set_facecolor(color)
            f.add_patch(
                mpatches.Rectangle(
                    (0.02, 0.02), 0.96, 0.96, fc="none", ec=color, lw=2.0
                )
            )
            return f

        left, right = _child("#ff0000"), _child("#0000ff")
        comp = left | right
        _svg, _pdf, img = _render_svg_pdf_png(comp, dpi=100.0)
        h, w = img.shape[:2]
        left_half = img[:, : w // 2, :]
        right_half = img[:, w // 2 :, :]
        red_left = int(
            np.sum(
                (left_half[:, :, 0] > 235)
                & (left_half[:, :, 1] < 20)
                & (left_half[:, :, 2] < 20)
            )
        )
        blue_right = int(
            np.sum(
                (right_half[:, :, 0] < 20)
                & (right_half[:, :, 1] < 20)
                & (right_half[:, :, 2] > 235)
            )
        )
        assert red_left > 5000
        assert blue_right > 5000

        # Weighted 1:2 compose keeps both children distinct and properly proportioned
        weighted = plt.compose([left, right], width_ratios=[1.0, 2.0])
        _wsvg, _wpdf, wimg = _render_svg_pdf_png(weighted, dpi=100.0)
        red_w = int(
            np.sum((wimg[:, :, 0] > 235) & (wimg[:, :, 1] < 20) & (wimg[:, :, 2] < 20))
        )
        blue_w = int(
            np.sum((wimg[:, :, 0] < 20) & (wimg[:, :, 1] < 20) & (wimg[:, :, 2] > 235))
        )
        assert red_w > 3000
        assert blue_w > red_w * 1.5

    def test_delaxes_last_host_preserves_overlays_and_reparent_rejects_cycles_atomically(
        self,
    ) -> None:
        fig, ax = plt.subplots(figsize=(5.0, 3.0))
        overlay = fig.add_axes([0.55, 0.2, 0.35, 0.6])
        overlay.set_facecolor("#ff0000")
        fig.add_patch(
            mpatches.Rectangle(
                (0.02, 0.02), 0.96, 0.96, fc="none", ec="#0000ff", lw=2.0
            )
        )

        # Deleting the sole real subplot must preserve independent overlay and patch
        fig.delaxes(ax)
        assert overlay in fig.axes
        assert len(fig.patches) == 1
        svg, _pdf, img = _render_svg_pdf_png(fig, dpi=100.0)
        assert "#ff0000" in svg
        assert "#0000ff" in svg
        assert int(np.sum((img[:, :, 0] > 235) & (img[:, :, 1] < 20))) > 2000

        # Atomic cycle rejection in reparent_figure_insets
        fig2, axs2 = plt.subplots(1, 2, figsize=(5.0, 3.0))
        ov2 = fig2.add_axes([0.1, 0.1, 0.4, 0.4])
        gc = ov2.inset_axes([0.1, 0.1, 0.5, 0.5], zoom=False)
        before_ids = list(fig2._handle.all_axes_ids())
        for bad_target in (ov2._id, gc._id):
            with pytest.raises(ValueError, match="subtree"):
                fig2._handle.reparent_figure_insets(axs2[0]._id, bad_target)
            assert list(fig2._handle.all_axes_ids()) == before_ids

    def test_from_json_and_apply_patch_reconcile_wrapper_state_and_bare_axes(
        self,
    ) -> None:
        fig, ax = plt.subplots(figsize=(4.0, 3.0))
        ax.set_title("LeftT", loc="left")
        ax.set_title("CenterT", loc="center")
        ax.set_title("RightT", loc="right")
        ax.set_axisbelow("line")
        ax.set_frame_on(False)
        ax.set_axis_off()

        restored = plt.Figure.from_json(fig.to_json())
        rax = restored.axes[0]
        assert rax.get_frame_on() is False
        assert rax.get_axisbelow() == "line"
        assert rax.get_title(loc="left") == "LeftT"
        assert rax.get_title(loc="center") == "CenterT"
        assert rax.get_title(loc="right") == "RightT"

        # Enabling setters must not early-exit on stale cached defaults
        rax.set_axis_on()
        rax.set_frame_on(True)
        cfg = json.loads(restored.to_json())["axes"][0]["config"]
        assert cfg.get("axis_on", True) is True
        assert cfg.get("frame_on", True) is True

        # apply_patch reconciles visibility, axisbelow, and titles
        restored.apply_patch(
            [
                {"op": "add", "path": "/axes/0/config/axis_on", "value": False},
                {"op": "add", "path": "/axes/0/config/frame_on", "value": False},
                {"op": "add", "path": "/axes/0/config/axisbelow", "value": "above"},
                {"op": "replace", "path": "/axes/0/config/ltitle", "value": "PatchedL"},
            ]
        )
        assert rax.get_frame_on() is False
        assert rax.get_axisbelow() is False
        assert rax.get_title(loc="left") == "PatchedL"

        # Custom spine edits while hidden survive set_axis_on()
        fig_sp, ax_sp = plt.subplots(figsize=(4.0, 3.0))
        ax_sp.set_axis_off()
        ax_sp.format(spines="top")
        ax_sp.set_axis_on()
        sp_cfg = json.loads(fig_sp.to_json())["axes"][0]["config"]["spines"]
        assert sp_cfg == {
            "left": False,
            "right": False,
            "top": True,
            "bottom": False,
        }

        # Bare figure roundtrip hides implicit backing canvas and preserves public axes IDs
        bare = plt.figure(figsize=(4.0, 3.0))
        ov = bare.add_axes([0.1, 0.1, 0.8, 0.8])
        ov.set_facecolor("#ff0000")
        bare2 = plt.Figure.from_json(bare.to_json())
        assert [a._id for a in bare2.axes] == [ov._id]

    def test_axisbelow_never_reorders_artists_and_respects_rc_context(self) -> None:
        fig, ax = plt.subplots(figsize=(4.0, 3.0))
        ax.format(xticks=[], yticks=[], grid=False, xlim=(0, 1), ylim=(0, 1))
        ax.plot([0.1, 0.9], [0.5, 0.5], lw=9.0, zorder=0, color="#0000ff")
        ax.add_patch(
            mpatches.Rectangle((0.2, 0.2), 0.6, 0.6, fc="#ff0000", ec="none", zorder=1)
        )
        for mode in (True, "line", False):
            ax.set_axisbelow(mode)
            _svg, _pdf, img = _render_svg_pdf_png(fig, dpi=100.0)
            cy, cx = img.shape[0] // 2, img.shape[1] // 2
            r, g, b = [int(v) for v in img[cy, cx, :3]]
            assert (r, g, b) == (255, 0, 0), f"mode={mode} reordered line above patch!"

        # rc.context({"axes.axisbelow": ...}) must take effect natively
        for rc_val, expected_json in ((False, "above"), ("line", "line")):
            with plt.rc.context({"axes.axisbelow": rc_val}):
                f_rc, a_rc = plt.subplots(figsize=(3.5, 2.5))
                assert a_rc.get_axisbelow() == rc_val
                cfg_rc = json.loads(f_rc.to_json())["axes"][0]["config"]
                assert cfg_rc.get("axisbelow") == expected_json

    def test_subplots_adjust_one_sided_margins_preserve_spacing_and_resize(
        self,
    ) -> None:
        for partial_kw in (
            {"left": 0.3, "top": 0.7},
            {"right": 0.8, "bottom": 0.1},
        ):
            fig, axs = plt.subplots(2, 2, figsize=(6.0, 4.0), share=False, tight=False)
            for a in axs.flat:
                a.format(xticks=[], yticks=[], spines="none")
            fig.subplots_adjust(wspace=0.3, hspace=0.4)
            fig.subplots_adjust(**partial_kw)
            for size in ((6.0, 4.0), (9.0, 6.0)):
                fig.set_size_inches(*size)
                lay = json.loads(fig._handle.layout_json())
                b0, b1, b2, _ = [a["plot_box"] for a in lay["axes"]]
                w_ratio = (b1["x"] - b0["x"]) / b0["width"] - 1.0
                h_ratio = (b2["y"] - b0["y"]) / b0["height"] - 1.0
                assert w_ratio == pytest.approx(0.3, abs=1e-3)
                assert h_ratio == pytest.approx(0.4, abs=1e-3)


# ---------------------------------------------------------------------------
# 9. Round 3 QA regressions: overlay stacking after delaxes, explicit internal
#    role flags in JSON round-trip, non-clobbering axis_off/axis_on spines,
#    and consistent default line zorder = 2 with axisbelow="line"
# ---------------------------------------------------------------------------


class TestRound3ParityRegressions:
    def test_overlay_stacking_order_preserved_after_delaxes_and_new_add_axes(
        self,
    ) -> None:
        for do_delete in (False, True):
            fig, axs = plt.subplots(1, 3, figsize=(6.0, 3.0))
            fig.add_axes([0.32, 0.2, 0.3, 0.5]).set_facecolor("#ff0000")
            if do_delete:
                fig.delaxes(axs[0])
            fig.add_axes([0.32, 0.2, 0.3, 0.5]).set_facecolor("#0000ff")

            _svg, _pdf, img = _render_svg_pdf_png(fig, dpi=144.0)
            # Newer blue overlay must sit on top of older red overlay regardless of host deletion
            r, g, b = [int(v) for v in img[240, 400, :3]]
            assert (r, g, b) == (0, 0, 255), (
                f"delete={do_delete}: expected blue on top, got {(r, g, b)}"
            )

    def test_json_roundtrip_explicit_internal_roles_across_all_four_edge_cases(
        self,
    ) -> None:
        from matplotlib.lines import Line2D

        # 1. Two overlays + figure-level Line2D (line-only artist canvas stays hidden)
        f1 = plt.figure(figsize=(5.0, 3.0))
        a1 = f1.add_axes([0.1, 0.1, 0.35, 0.8])
        b1 = f1.add_axes([0.55, 0.1, 0.35, 0.8])
        f1.add_artist(Line2D([0.1, 0.9], [0.9, 0.9], color="green", lw=2.0))
        g1 = plt.Figure.from_json(f1.to_json())
        assert [a._id for a in g1.axes] == [a1._id, b1._id]
        assert g1._figure_patch_axes is not None

        # 2. Real grid subplot with axis_off + two overlays + border (grid subplot stays public)
        f2, ax2 = plt.subplots(figsize=(5.0, 3.0))
        ax2.set_axis_off()
        o2a = f2.add_axes([0.1, 0.1, 0.35, 0.8])
        o2b = f2.add_axes([0.55, 0.1, 0.35, 0.8])
        f2.add_patch(
            mpatches.Rectangle((0.03, 0.03), 0.94, 0.94, fc="none", ec="green", lw=2.0)
        )
        g2 = plt.Figure.from_json(f2.to_json())
        assert [a._id for a in g2.axes] == [ax2._id, o2a._id, o2b._id]

        # 3. Full-canvas user positioned axes with unit limits, axis_off, and data rectangle
        f3 = plt.figure(figsize=(5.0, 3.0))
        u3 = f3.add_axes([0.0, 0.0, 1.0, 1.0])
        u3.format(xlim=(0.0, 1.0), ylim=(0.0, 1.0))
        u3.set_axis_off()
        u3.add_patch(mpatches.Rectangle((0.2, 0.2), 0.6, 0.6, fc="red"))
        g3 = plt.Figure.from_json(f3.to_json())
        assert [a._id for a in g3.axes] == [u3._id]

        # 4. Bare figure after deleting its only positioned axes stays empty
        f4 = plt.figure(figsize=(5.0, 3.0))
        u4 = f4.add_axes([0.1, 0.1, 0.35, 0.8])
        f4.delaxes(u4)
        g4 = plt.Figure.from_json(f4.to_json())
        assert g4.axes == []

    def test_axis_off_on_never_clobbers_spines_across_repeated_calls_reload_and_patch(
        self,
    ) -> None:
        all_false = {"left": False, "right": False, "top": False, "bottom": False}
        left_only = {"left": True, "right": False, "top": False, "bottom": False}
        right_only = {"left": False, "right": True, "top": False, "bottom": False}

        # Repeated set_axis_on() after spines="none" must keep spines all-False
        fig, ax = plt.subplots(figsize=(4.0, 3.0))
        ax.format(spines="none")
        ax.set_axis_off()
        for _ in range(3):
            ax.set_axis_on()
            assert json.loads(fig.to_json())["axes"][0]["config"]["spines"] == all_false

        # Left-only spines saved while hidden survive JSON reload + set_axis_on()
        fig2, ax2 = plt.subplots(figsize=(4.0, 3.0))
        ax2.format(spines=["left"])
        ax2.set_axis_off()
        reloaded = plt.Figure.from_json(fig2.to_json())
        reloaded.axes[0].set_axis_on()
        assert (
            json.loads(reloaded.to_json())["axes"][0]["config"]["spines"] == left_only
        )

        # Right-only spine patch applied while hidden survives set_axis_on()
        fig3, ax3 = plt.subplots(figsize=(4.0, 3.0))
        ax3.format(spines=["left"])
        ax3.set_axis_off()
        fig3.apply_patch(
            [{"op": "add", "path": "/axes/0/config/spines", "value": right_only}]
        )
        ax3.set_axis_on()
        assert json.loads(fig3.to_json())["axes"][0]["config"]["spines"] == right_only

    def test_default_lines_all_sit_above_grid_with_axisbelow_line(self) -> None:
        fig, ax = plt.subplots(figsize=(4.0, 3.0))
        ax.format(
            xlim=(0, 1),
            ylim=(0, 1),
            xticks=[0.5],
            yticks=[],
            grid=True,
            gridcolor="#00ff00",
            gridalpha=1.0,
            gridlinewidth=4.0,
        )
        ax.set_axisbelow("line")
        for y in (0.25, 0.5, 0.75):
            ax.plot([0.1, 0.9], [y, y], color="#0000ff", lw=7.0)

        spec = json.loads(fig.to_json())
        assert [s["Line"]["zorder"] for s in spec["axes"][0]["series"]] == [2, 2, 2]

        _svg, _pdf, img = _render_svg_pdf_png(fig, dpi=144.0)
        pb = json.loads(fig._handle.layout_json())["axes"][0]["plot_box"]
        for t in (0.25, 0.5, 0.75):
            px = round(2.0 * pb["x"] + pb["width"])
            py = round(2.0 * (pb["y"] + (1.0 - t) * pb["height"]))
            r, g, b = [int(v) for v in img[py, px, :3]]
            assert (r, g, b) == (0, 0, 255), (
                f"line at y={t} fell below green grid: got {(r, g, b)}"
            )


# ---------------------------------------------------------------------------
# 10. Round 4 QA regressions: composed overlay order after delaxes,
#     from_json public axes ordering, composed bare-figure roles & full-plate
#     figure patches, and host-owned transform="figure" inset exclusion
# ---------------------------------------------------------------------------


class TestRound4ParityRegressions:
    def test_composed_overlay_order_and_json_axes_order_after_delaxes(self) -> None:
        fig, axs = plt.subplots(1, 3, figsize=(6.0, 3.0))
        first = fig.add_axes([0.32, 0.2, 0.3, 0.5])
        first.set_facecolor("#ff0000")
        first.set_title("first")
        fig.delaxes(axs[0])
        second = fig.add_axes([0.32, 0.2, 0.3, 0.5])
        second.set_facecolor("#0000ff")
        second.set_title("second")

        # Reloading preserves public axes ordering & titles
        reloaded = plt.Figure.from_json(fig.to_json())
        assert [a._id for a in reloaded.axes] == [a._id for a in fig.axes]
        assert [a.get_title() for a in reloaded.axes] == [
            a.get_title() for a in fig.axes
        ]

        # Both `|` and `plt.compose` keep newer blue overlay strictly above older red overlay
        right, _ = plt.subplots(figsize=(3.0, 3.0))
        for composed in (fig | right, plt.compose([fig, right])):
            _svg, _pdf, img = _render_svg_pdf_png(composed, dpi=144.0)
            red_px = int(
                np.sum(
                    (img[:, :, 0] == 255) & (img[:, :, 1] == 0) & (img[:, :, 2] == 0)
                )
            )
            blue_px = int(
                np.sum(
                    (img[:, :, 0] == 0) & (img[:, :, 1] == 0) & (img[:, :, 2] == 255)
                )
            )
            assert red_px == 0
            assert blue_px > 20000

    def test_composed_bare_figures_roles_full_plate_patch_and_figure_inset_exclusion(
        self,
    ) -> None:
        from matplotlib.lines import Line2D

        def _child() -> plt.Figure:
            f = plt.figure(figsize=(3.0, 3.0))
            f.add_axes([0.16, 0.22, 0.68, 0.56])
            f.add_artist(Line2D([0.15, 0.85], [0.88, 0.88], color="green", lw=2.0))
            return f

        direct_plate = _child() | _child()
        reloaded_plate = plt.Figure.from_json(direct_plate.to_json())

        # Only user-positioned axes appear in public `fig.axes` (internal backing hosts excluded)
        assert len(direct_plate.axes) == 2
        assert [a._id for a in reloaded_plate.axes] == [
            a._id for a in direct_plate.axes
        ]

        # Adding a full-figure rectangle after reload spans the entire plate, not just right child
        for plate in (direct_plate, reloaded_plate):
            plate.add_patch(
                mpatches.Rectangle(
                    (0.04, 0.04), 0.92, 0.92, fc="none", ec="#ff0000", lw=3.0
                )
            )
            _svg, _pdf, img = _render_svg_pdf_png(plate, dpi=120.0)
            mid_row = img[img.shape[0] // 2]
            xs = [
                i
                for i in range(img.shape[1])
                if int(mid_row[i, 0]) > 235
                and int(mid_row[i, 1]) < 20
                and int(mid_row[i, 2]) < 20
            ]
            assert xs, "Expected red full-plate border pixels"
            assert min(xs) / img.shape[1] < 0.08
            assert max(xs) / img.shape[1] > 0.92

        # Host-owned `ax.inset_axes(..., transform="figure")` must NOT leak into `fig.axes` on reload
        fig_ins, ax_ins = plt.subplots(figsize=(4.0, 3.0))
        ins = ax_ins.inset_axes([0.1, 0.2, 0.3, 0.4], transform="figure", zoom=False)
        ins.set_facecolor("#ff0000")
        fig_ins_reloaded = plt.Figure.from_json(fig_ins.to_json())
        assert [a._id for a in fig_ins.axes] == [ax_ins._id]
        assert [a._id for a in fig_ins_reloaded.axes] == [ax_ins._id]
