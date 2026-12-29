"""Regression tests for mutable _TextProxy, path-only FancyArrowPatch, and LineCollection."""

from __future__ import annotations

import io
import json
import re
from typing import Any

import matplotlib.patches as mpatches
import numpy as np
import pytest
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize
from matplotlib.path import Path as MPath
from PIL import Image

import plotato as plt
from plotato._axes_helpers_proxies import _TextProxy


def _png_rgba(fig: plt.Figure, dpi: int = 96) -> np.ndarray:
    raw = fig.to_png(dpi=dpi)
    assert raw[:8] == b"\x89PNG\r\n\x1a\n"
    return np.asarray(Image.open(io.BytesIO(raw)).convert("RGBA"))


def _changed_pixels(img_a: np.ndarray, img_b: np.ndarray, thresh: int = 12) -> int:
    diff = np.abs(img_a.astype(np.int16) - img_b.astype(np.int16)).sum(axis=-1)
    return int((diff > thresh).sum())


# ---------------------------------------------------------------------------
# 1. Mutable _TextProxy (ax.text, ax.texts, fig.text, linespacing)
# ---------------------------------------------------------------------------


class TestMutableTextProxy:
    def test_ax_text_returns_live_proxy_and_mutates_svg_and_png(self) -> None:
        fig, ax = plt.subplots(refwidth=3.5)
        ax.plot([0.0, 10.0], [0.0, 10.0], color="#cbd5e1")
        txt = ax.text(2.0, 2.0, "Initial label", color="#1d4ed8", fontsize=11.0)

        assert isinstance(txt, _TextProxy)
        assert ax.texts[0] is txt
        assert txt.get_x() == pytest.approx(2.0)
        assert txt.get_y() == pytest.approx(2.0)
        assert txt.get_position() == pytest.approx((2.0, 2.0))

        svg_before = fig.to_svg()
        png_before = _png_rgba(fig)
        assert "Initial label" in svg_before
        assert "#1d4ed8" in svg_before

        # Mutate via ax.texts[0] to prove both returned handle and ax.texts[i] propagate.
        ax.texts[0].set_x(5.5)
        ax.texts[0].set_y(8.0)
        ax.texts[0].set_text("Moved label")
        ax.texts[0].set_color("#dc2626")
        ax.texts[0].set_fontsize(14.0)
        ax.texts[0].set_ha("center")
        ax.texts[0].set_va("top")
        ax.texts[0].set_rotation(15.0)
        ax.texts[0].set_alpha(0.75)
        ax.texts[0].set_zorder(9.0)

        assert txt.get_position() == pytest.approx((5.5, 8.0))
        assert txt.get_text() == "Moved label"
        assert txt.get_alpha() == pytest.approx(0.75)
        assert txt.get_zorder() == pytest.approx(9.0)

        svg_after = fig.to_svg()
        png_after = _png_rgba(fig)

        assert svg_after != svg_before
        assert "Moved label" in svg_after
        assert "Initial label" not in svg_after
        assert "#dc2626" in svg_after
        assert 'font-size="14.00"' in svg_after
        assert 'text-anchor="middle"' in svg_after
        assert _changed_pixels(png_before, png_after) > 80

    def test_set_position_and_set_linespacing_visibly_change_svg_and_png(self) -> None:
        fig, ax = plt.subplots(refwidth=3.5)
        ax.format(xlim=(0.0, 1.0), ylim=(0.0, 1.0))
        txt = ax.text(
            0.5,
            0.5,
            "Alpha line\nBeta line\nGamma line",
            ha="center",
            va="center",
            fontsize=12.0,
        )
        assert txt.get_linespacing() == pytest.approx(1.2)

        txt.set_linespacing(1.0)
        svg_tight = fig.to_svg()
        png_tight = _png_rgba(fig)

        ax.texts[0].set_linespacing(2.6)
        assert txt.get_linespacing() == pytest.approx(2.6)
        svg_wide = fig.to_svg()
        png_wide = _png_rgba(fig)

        assert svg_tight != svg_wide
        assert "1.00em" in svg_tight
        assert "2.60em" in svg_wide
        assert _changed_pixels(png_tight, png_wide) > 80

        # Moving via set_position shifts rendered SVG y coordinate.
        m_before = re.search(r'<text[^>]* y="([0-9.]+)"[^>]*>.*?Alpha line', svg_wide)
        assert m_before is not None
        y_svg_before = float(m_before.group(1))

        txt.set_position((0.5, 0.2))
        assert txt.get_position() == pytest.approx((0.5, 0.2))
        svg_moved = fig.to_svg()
        m_after = re.search(r'<text[^>]* y="([0-9.]+)"[^>]*>.*?Alpha line', svg_moved)
        assert m_after is not None
        y_svg_after = float(m_after.group(1))
        assert abs(y_svg_after - y_svg_before) > 15.0

    def test_set_visible_toggle_and_remove_preserve_siblings(self) -> None:
        fig, ax = plt.subplots(refwidth=3.5)
        ax.format(xlim=(0.0, 1.0), ylim=(0.0, 1.0))
        t0 = ax.text(0.3, 0.7, "KeepMe", color="#111827", fontsize=11.0)
        t1 = ax.text(
            0.3,
            0.3,
            "ToggleMe",
            color="#dc2626",
            fontsize=11.0,
            bbox={"facecolor": "#fef08a", "edgecolor": "#dc2626"},
        )

        svg_vis = fig.to_svg()
        png_vis = _png_rgba(fig)
        assert "KeepMe" in svg_vis and "ToggleMe" in svg_vis

        t1.set_visible(False)
        assert not t1.get_visible()
        svg_hid = fig.to_svg()
        png_hid = _png_rgba(fig)
        assert "KeepMe" in svg_hid
        assert "ToggleMe" not in svg_hid
        assert "#fef08a" not in svg_hid
        assert _changed_pixels(png_vis, png_hid) > 50

        t1.set_visible(True)
        svg_restored = fig.to_svg()
        assert "ToggleMe" in svg_restored

        t1.remove()
        assert len(ax.texts) == 1
        assert ax.texts[0] is t0
        svg_removed = fig.to_svg()
        assert "ToggleMe" not in svg_removed
        assert "KeepMe" in svg_removed

        # Sibling proxy remains live after another text was removed.
        t0.set_text("SiblingUpdated")
        svg_sib = fig.to_svg()
        assert "SiblingUpdated" in svg_sib

    def test_blended_transform_and_fig_text_mutations_propagate(self) -> None:
        fig, ax = plt.subplots(refwidth=3.5)
        ax.format(xlim=(0.0, 10.0), ylim=(0.0, 100.0))
        t_blend = ax.text(5.0, 0.2, "Blended", transform=ax.get_xaxis_transform())
        svg_b0 = fig.to_svg()
        t_blend.set_y(0.85)
        svg_b1 = fig.to_svg()
        assert svg_b0 != svg_b1

        ft = fig.text(0.5, 0.92, "FigHeader\nLine2", ha="center", fontsize=11.0)
        svg_f0 = fig.to_svg()
        ft.set_y(0.06)
        ft.set_linespacing(2.2)
        ft.set_color("#0f766e")
        svg_f1 = fig.to_svg()
        assert svg_f0 != svg_f1
        assert "#0f766e" in svg_f1
        assert "2.20em" in svg_f1

    def test_invalid_linespacing_raises(self) -> None:
        fig, ax = plt.subplots()
        txt = ax.text(0.5, 0.5, "A\nB")
        with pytest.raises(ValueError, match="linespacing"):
            txt.set_linespacing(0.0)
        with pytest.raises(ValueError, match="linespacing"):
            txt.set_linespacing(-1.5)
        with pytest.raises(ValueError, match="linespacing"):
            txt.set_linespacing(float("nan"))

    def test_unmutated_ax_text_avoids_full_to_json(self) -> None:
        fig, ax = plt.subplots()
        real_handle = fig._handle
        to_json_calls = 0

        class _CountingHandle:
            def __init__(self, raw: Any) -> None:
                self._raw = raw

            def to_json(self) -> str:
                nonlocal to_json_calls
                to_json_calls += 1
                return self._raw.to_json()

            def __getattr__(self, name: str) -> Any:
                return getattr(self._raw, name)

        proxy = _CountingHandle(real_handle)
        fig._handle = proxy
        ax._handle = proxy
        ax.plot([0.0, 1.0], [0.0, 1.0])
        ax.text(0.5, 0.5, "Static label")
        svg = fig.to_svg()
        assert "Static label" in svg
        assert to_json_calls == 0


# ---------------------------------------------------------------------------
# 2. Path-only FancyArrowPatch(path=MPath(...))
# ---------------------------------------------------------------------------


class TestPathOnlyFancyArrowPatch:
    def _render_blank_and_arrow(
        self, patch: Any
    ) -> tuple[str, str, np.ndarray, np.ndarray]:
        fig_b, ax_b = plt.subplots(refwidth=3.5)
        ax_b.format(xlim=(0.0, 2.0), ylim=(0.0, 2.0))
        svg_b = fig_b.to_svg()
        png_b = _png_rgba(fig_b)

        fig, ax = plt.subplots(refwidth=3.5)
        ax.format(xlim=(0.0, 2.0), ylim=(0.0, 2.0))
        ax.add_patch(patch)
        svg = fig.to_svg()
        png = _png_rgba(fig)
        return svg_b, svg, png_b, png

    def test_curve3_dashed_filled_head_renders_svg_and_png(self) -> None:
        path = MPath(
            [(0.2, 0.2), (1.0, 1.9), (1.8, 0.4)],
            [MPath.MOVETO, MPath.CURVE3, MPath.CURVE3],
        )
        arrow = mpatches.FancyArrowPatch(
            path=path,
            arrowstyle="-|>",
            mutation_scale=16.0,
            linestyle="--",
            linewidth=2.0,
            color="#dc2626",
            alpha=0.9,
            zorder=5,
        )
        svg_b, svg, png_b, png = self._render_blank_and_arrow(arrow)
        assert svg != svg_b
        assert "#dc2626" in svg
        assert "stroke-dasharray" in svg
        assert "<polygon" in svg
        assert _changed_pixels(png_b, png) > 150

    def test_curve4_double_headed_and_tangent_orientation(self) -> None:
        # Cubic Bezier whose end tangent points steeply upward (+y) and start tangent points rightward (+x).
        path = MPath(
            [(0.2, 0.4), (0.9, 0.4), (1.7, 0.6), (1.7, 1.7)],
            [MPath.MOVETO, MPath.CURVE4, MPath.CURVE4, MPath.CURVE4],
        )
        arrow = mpatches.FancyArrowPatch(
            path=path,
            arrowstyle="<|-|>",
            mutation_scale=15.0,
            linewidth=1.8,
            color="#2563eb",
            shrinkA=0.0,
            shrinkB=0.0,
        )
        fig, ax = plt.subplots(refwidth=3.5)
        ax.format(xlim=(0.0, 2.0), ylim=(0.0, 2.0))
        ax.add_patch(arrow)
        svg = fig.to_svg()
        assert "#2563eb" in svg

        spec = json.loads(fig._handle.to_json())
        patches = spec["axes"][0]["patches"]
        polys = [p["Polygon"]["points"] for p in patches if "Polygon" in p]
        assert len(polys) == 2

        # End head (polys[0]) tip at ~(1.7, 1.7) should point predominantly upward (tip_y > base_y).
        tip_end = polys[0][0]
        base_end_y = 0.5 * (polys[0][1][1] + polys[0][2][1])
        assert tip_end[0] == pytest.approx(1.7, abs=0.08)
        assert tip_end[1] == pytest.approx(1.7, abs=0.08)
        assert tip_end[1] > base_end_y

        # Start head (polys[1]) tip at ~(0.2, 0.4) should point leftward (tip_x < base_x).
        tip_start = polys[1][0]
        base_start_x = 0.5 * (polys[1][1][0] + polys[1][2][0])
        assert tip_start[0] == pytest.approx(0.2, abs=0.08)
        assert tip_start[1] == pytest.approx(0.4, abs=0.08)
        assert tip_start[0] < base_start_x

    def test_straight_lineto_closepoly_and_arrowstyles(self) -> None:
        # Open chevron <-> on straight LINETO path
        p_open = mpatches.FancyArrowPatch(
            path=MPath([(0.2, 0.3), (1.0, 1.2), (1.8, 1.5)]),
            arrowstyle="<->",
            mutation_scale=14.0,
            linewidth=2.0,
            color="#0f766e",
        )
        svg_b, svg_open, png_b, png_open = self._render_blank_and_arrow(p_open)
        assert "#0f766e" in svg_open
        assert _changed_pixels(png_b, png_open) > 100

        # CLOSEPOLY with native Plotato FancyArrowPatch(path=...)
        p_closed = plt.FancyArrowPatch(
            path=MPath(
                [(0.3, 0.3), (1.6, 0.3), (1.0, 1.6), (0.0, 0.0)],
                [MPath.MOVETO, MPath.LINETO, MPath.LINETO, MPath.CLOSEPOLY],
            ),
            arrowstyle="-|>",
            mutation_scale=14.0,
            color="#9333ea",
        )
        _, svg_closed, _, png_closed = self._render_blank_and_arrow(p_closed)
        assert "#9333ea" in svg_closed
        assert _changed_pixels(png_b, png_closed) > 150

        # Shrink trims endpoint visibly
        fig_s0, ax_s0 = plt.subplots(refwidth=3.5)
        ax_s0.format(xlim=(0.0, 2.0), ylim=(0.0, 2.0))
        ax_s0.add_patch(
            mpatches.FancyArrowPatch(
                path=MPath([(0.2, 1.0), (1.8, 1.0)]),
                arrowstyle="-|>",
                mutation_scale=12.0,
                shrinkA=0.0,
                shrinkB=0.0,
                color="#111827",
            )
        )
        svg_s0 = fig_s0.to_svg()

        fig_s1, ax_s1 = plt.subplots(refwidth=3.5)
        ax_s1.format(xlim=(0.0, 2.0), ylim=(0.0, 2.0))
        ax_s1.add_patch(
            mpatches.FancyArrowPatch(
                path=MPath([(0.2, 1.0), (1.8, 1.0)]),
                arrowstyle="-|>",
                mutation_scale=12.0,
                shrinkA=25.0,
                shrinkB=25.0,
                color="#111827",
            )
        )
        svg_s1 = fig_s1.to_svg()
        assert svg_s0 != svg_s1

    def test_axes_transform_and_pos_a_pos_b_regression(self) -> None:
        fig, ax = plt.subplots(refwidth=3.5)
        ax.plot([10.0, 20.0], [100.0, 200.0], color="#94a3b8")
        xlim_before = ax.get_xlim()

        ax.add_patch(
            mpatches.FancyArrowPatch(
                path=MPath(
                    [(0.15, 0.2), (0.5, 0.85), (0.85, 0.3)],
                    [MPath.MOVETO, MPath.CURVE3, MPath.CURVE3],
                ),
                arrowstyle="-|>",
                mutation_scale=14.0,
                color="#ea580c",
                transform=ax.transAxes,
            )
        )
        # Existing posA/posB arrow alongside path-only arrow
        ax.add_patch(
            mpatches.FancyArrowPatch(
                (11.0, 120.0),
                (19.0, 180.0),
                arrowstyle="-|>",
                connectionstyle="arc3,rad=0.2",
                mutation_scale=14.0,
                color="#16a34a",
            )
        )
        svg = fig.to_svg()
        assert "#ea580c" in svg
        assert "#16a34a" in svg
        assert ax.get_xlim() == xlim_before


# ---------------------------------------------------------------------------
# 3. ax.add_collection(LineCollection(...))
# ---------------------------------------------------------------------------


class TestLineCollection:
    def test_per_segment_styles_render_svg_png_and_autolim(self) -> None:
        fig_blank, ax_blank = plt.subplots(refwidth=3.5)
        ax_blank.format(xlim=(-1.0, 5.0), ylim=(-1.0, 5.0))
        png_blank = _png_rgba(fig_blank)

        fig, ax = plt.subplots(refwidth=3.5)
        segs = [
            [(0.0, 0.0), (2.0, 4.0), (4.0, 1.0)],
            [(0.0, 3.5), (4.0, 3.5)],
            [(1.0, 0.5), (3.5, 2.5)],
        ]
        lc = LineCollection(
            segs,
            colors=["#dc2626", "#2563eb", "#16a34a"],
            linewidths=[1.5, 3.0, 2.2],
            linestyles=["-", "--", ":"],
            alpha=0.85,
            zorder=4,
            capstyle="round",
        )
        ret = ax.add_collection(lc, autolim=True)
        assert ret is lc
        assert lc in ax.collections

        xlim = ax.get_xlim()
        ylim = ax.get_ylim()
        assert xlim[0] <= 0.0 and xlim[1] >= 4.0
        assert ylim[0] <= 0.0 and ylim[1] >= 4.0

        ax.format(xlim=(-1.0, 5.0), ylim=(-1.0, 5.0))
        svg = fig.to_svg()
        png = _png_rgba(fig)
        assert "#dc2626" in svg
        assert "#2563eb" in svg
        assert "#16a34a" in svg
        assert "stroke-dasharray" in svg
        assert 'stroke-linecap="round"' in svg
        assert _changed_pixels(png_blank, png) > 200

    def test_colormap_array_and_post_hoc_mutations(self) -> None:
        segs = [
            [(0.0, 0.0), (3.0, 0.5)],
            [(0.0, 1.5), (3.0, 2.0)],
            [(0.0, 3.0), (3.0, 3.5)],
        ]
        fig, ax = plt.subplots(refwidth=3.5)
        lc = LineCollection(
            segs, cmap="viridis", norm=Normalize(0.0, 10.0), linewidths=2.5
        )
        lc.set_array(np.array([1.0, 5.0, 9.0]))
        ax.add_collection(lc)

        svg_initial = fig.to_svg()
        png_initial = _png_rgba(fig)

        # Mutate cmap + clim + linewidth + alpha post-hoc
        lc.set_cmap("plasma")
        lc.set_clim(0.0, 6.0)
        lc.set_linewidth(4.0)
        lc.set_alpha(0.55)
        svg_mutated = fig.to_svg()
        png_mutated = _png_rgba(fig)
        assert svg_mutated != svg_initial
        assert _changed_pixels(png_initial, png_mutated) > 100

        # Mutate explicit color overriding array (matching Matplotlib precedence)
        lc.set_color("#e11d48")
        svg_recolored = fig.to_svg()
        assert "#e11d48" in svg_recolored

        # Hide and restore via set_visible
        lc.set_visible(False)
        svg_hidden = fig.to_svg()
        assert "#e11d48" not in svg_hidden
        lc.set_visible(True)
        svg_shown = fig.to_svg()
        assert "#e11d48" in svg_shown

    def test_autolim_false_nan_safety_empty_and_transform(self) -> None:
        fig, ax = plt.subplots(refwidth=3.5)
        ax.plot([0.0, 10.0], [0.0, 10.0], color="#94a3b8")
        xlim_orig = ax.get_xlim()
        ylim_orig = ax.get_ylim()

        # Empty collection should not fail or alter limits
        ax.add_collection(LineCollection([]))
        # autolim=False with far-away segment must not expand limits
        ax.add_collection(
            LineCollection([[(500.0, 500.0), (600.0, 600.0)]], colors="#dc2626"),
            autolim=False,
        )
        assert ax.get_xlim() == xlim_orig
        assert ax.get_ylim() == ylim_orig

        # NaN gaps and degenerate segments handled cleanly
        nan_segs = [
            [(1.0, 1.0), (3.0, np.nan), (5.0, 5.0), (8.0, 8.0)],
            [(np.nan, np.nan), (np.nan, np.nan)],
            [(2.0, 2.0)],
        ]
        ax.add_collection(
            LineCollection(nan_segs, colors="#0284c7", linewidths=2.0),
            autolim=False,
        )

        # Axes-fraction transform does not pollute data limits and resyncs on late xlim
        lc_axes = LineCollection(
            [[(0.1, 0.9), (0.9, 0.9)]],
            colors="#7c3aed",
            linewidths=2.5,
            transform=ax.transAxes,
        )
        ax.add_collection(lc_axes)
        assert ax.get_xlim() == xlim_orig

        ax.format(xlim=(0.0, 20.0), ylim=(0.0, 20.0))
        svg = fig.to_svg()
        png = _png_rgba(fig)
        assert "#0284c7" in svg
        assert "#7c3aed" in svg
        assert png.shape[0] > 100 and png.shape[1] > 100

        # Verify late-xlim transAxes segment was resynced to x in [2, 18], y = 18.
        spec = json.loads(fig._handle.to_json())
        axes_lines = [
            s["Line"]
            for s in spec["axes"][0]["series"]
            if isinstance(s, dict) and "Line" in s
        ]
        purple_lines = [
            ln
            for ln in axes_lines
            if ln.get("color")
            and abs(ln["color"]["r"] - 124 / 255) < 0.02
            and abs(ln["color"]["b"] - 237 / 255) < 0.02
        ]
        assert len(purple_lines) == 1
        assert purple_lines[0]["x"] == pytest.approx([2.0, 18.0], abs=0.2)
        assert purple_lines[0]["y"] == pytest.approx([18.0, 18.0], abs=0.2)


# ---------------------------------------------------------------------------
# 4. Edge-Case Parity Regression Matrix
# ---------------------------------------------------------------------------


def _red_pixel_mask(arr: np.ndarray) -> np.ndarray:
    return (arr[:, :, 0] > 160) & (arr[:, :, 1] < 90) & (arr[:, :, 2] < 90)


def _blue_pixel_mask(arr: np.ndarray) -> np.ndarray:
    return (arr[:, :, 2] > 140) & (arr[:, :, 0] < 90) & (arr[:, :, 1] < 130)


class TestParityEdgeCaseRegressions:
    def test_blocker1_nan_gap_stays_broken_in_line_collection_and_path_arrow(
        self,
    ) -> None:
        gap = [(0.1, 0.5), (0.3, 0.5), (np.nan, np.nan), (0.7, 0.5), (0.9, 0.5)]

        # LineCollection must preserve NaN gap from get_paths() with zero red pixels in gap.
        fig_lc, ax_lc = plt.subplots(refwidth=2.6, refaspect=1)
        ax_lc.format(xlim=(0.0, 1.0), ylim=(0.0, 1.0), grid=False)
        ax_lc.add_collection(LineCollection([gap], colors="#dd2233", linewidths=4.0))
        svg_lc = fig_lc.to_svg()
        png_lc = _png_rgba(fig_lc)
        rm_lc = _red_pixel_mask(png_lc)
        mid = png_lc.shape[1] // 2
        assert rm_lc[:, mid - 8 : mid + 8].sum() == 0
        assert rm_lc[:, : mid - 8].sum() > 40
        assert rm_lc[:, mid + 8 :].sum() > 40
        assert len(re.findall(r'stroke="#dd2233"', svg_lc)) >= 1
        # Verify SVG path contains two separate move commands (broken stroke).
        m_paths = re.findall(r'<path[^>]*d="([^"]+)"[^>]*stroke="#dd2233"', svg_lc)
        if not m_paths:
            m_paths = re.findall(r'<path[^>]*stroke="#dd2233"[^>]*d="([^"]+)"', svg_lc)
        assert m_paths and m_paths[0].count("M") >= 2

        # Path-only FancyArrowPatch must also split subpaths at nonfinite vertices.
        fig_pa, ax_pa = plt.subplots(refwidth=2.6, refaspect=1)
        ax_pa.format(xlim=(0.0, 1.0), ylim=(0.0, 1.0), grid=False)
        ax_pa.add_patch(
            mpatches.FancyArrowPatch(
                path=MPath(gap),
                arrowstyle="-",
                color="#dd2233",
                linewidth=3.0,
                shrinkA=0.0,
                shrinkB=0.0,
            )
        )
        png_pa = _png_rgba(fig_pa)
        rm_pa = _red_pixel_mask(png_pa)
        mid_pa = png_pa.shape[1] // 2
        assert rm_pa[:, mid_pa - 8 : mid_pa + 8].sum() == 0
        assert rm_pa[:, : mid_pa - 8].sum() > 20
        assert rm_pa[:, mid_pa + 8 :].sum() > 20

    def test_blocker2_cla_detaches_collections_arrows_and_text_slots(self) -> None:
        line = [(0.1, 0.5), (0.9, 0.5)]

        # 2a. Transformed LineCollection cleared by cla() must not overwrite new plot.
        fig1, ax1 = plt.subplots(refwidth=2.6, refaspect=1)
        ax1.format(xlim=(0.0, 1.0), ylim=(0.0, 1.0), grid=False)
        old_tf = LineCollection(
            [line], colors="#dd2233", linewidths=4.0, transform=ax1.transAxes
        )
        ax1.add_collection(old_tf)
        ax1.cla()
        ax1.format(xlim=(10.0, 20.0), ylim=(10.0, 20.0), grid=False)
        ax1.plot([11.0, 19.0], [18.0, 18.0], color="#2255dd", linewidth=4.0)
        png1 = _png_rgba(fig1)
        assert len(ax1.collections) == 0
        assert _red_pixel_mask(png1).sum() == 0
        assert _blue_pixel_mask(png1).sum() > 100

        # 2b. Data-coordinate LineCollection mutated after cla() must not overwrite new plot.
        fig2, ax2 = plt.subplots(refwidth=2.6, refaspect=1)
        old_data = LineCollection(
            [[(0.1, 0.2), (0.9, 0.2)]], colors="#dd2233", linewidths=4.0
        )
        ax2.add_collection(old_data)
        ax2.cla()
        ax2.plot([0.1, 0.9], [0.8, 0.8], color="#2255dd", linewidth=4.0)
        old_data.set_color("#dd2233")
        old_data.set_linewidth(6.0)
        png2 = _png_rgba(fig2)
        assert _red_pixel_mask(png2).sum() == 0
        assert _blue_pixel_mask(png2).sum() > 100

        # 2c. Queued and removed text proxies before/after cla() must not overwrite replacement text.
        fig3, ax3 = plt.subplots(refwidth=2.6, refaspect=1)
        old_t = ax3.text(0.2, 0.2, "Old", color="#dd2233")
        old_t.set_text("Queued")
        old_rem = ax3.text(0.4, 0.4, "RemovedBeforeCla", color="#dd2233")
        old_rem.remove()
        ax3.cla()
        new_t = ax3.text(0.5, 0.5, "Replacement", color="#2255dd")
        svg3 = fig3.to_svg()
        assert new_t.get_text() == "Replacement"
        assert "Replacement" in svg3
        assert "Queued" not in svg3
        assert "Old" not in svg3

        # Mutating/removing detached proxy after cla() must be a no-op on the scene.
        old_t.set_text("StaleGhost")
        old_t.remove()
        svg3_after = fig3.to_svg()
        assert "Replacement" in svg3_after
        assert "StaleGhost" not in svg3_after

    @pytest.mark.parametrize("cls", [mpatches.FancyArrowPatch, plt.FancyArrowPatch])
    def test_blocker3_path_arrow_live_setters_and_initial_invisible(
        self, cls: Any
    ) -> None:
        line = [(0.1, 0.5), (0.9, 0.5)]
        fig, ax = plt.subplots(refwidth=2.6, refaspect=1)
        ax.format(xlim=(0.0, 1.0), ylim=(0.0, 1.0), grid=False)
        p = cls(
            path=MPath(line, [MPath.MOVETO, MPath.LINETO]),
            arrowstyle="-|>",
            color="#dd2233",
            linewidth=2.0,
            mutation_scale=22.0,
            shrinkA=0.0,
            shrinkB=0.0,
        )
        ax.add_patch(p)
        png_vis = _png_rgba(fig)
        assert _red_pixel_mask(png_vis).sum() > 120

        # Hide via set_visible(False)
        p.set_visible(False)
        png_hid = _png_rgba(fig)
        assert _red_pixel_mask(png_hid).sum() == 0

        # Reveal and mutate color, linewidth, linestyle, arrowstyle, mutation_scale, alpha, shrinkB
        p.set_visible(True)
        p.set_color("#2255dd")
        p.set_linewidth(6.0)
        p.set_linestyle("--")
        p.set_arrowstyle("<->")
        p.set_mutation_scale(36.0)
        p.set_alpha(0.5)
        svg_mut1 = fig.to_svg()
        png_mut1 = _png_rgba(fig)
        assert "#2255dd" in svg_mut1
        assert "stroke-dasharray" in svg_mut1
        assert _red_pixel_mask(png_mut1).sum() == 0
        assert _changed_pixels(png_hid, png_mut1) > 150

        # Mutate shrinkB directly and verify SVG/PNG updates
        p.shrinkB = 40.0
        svg_shrunk = fig.to_svg()
        assert svg_shrunk != svg_mut1

        # Initial visible=False -> later set_visible(True) reveals arrow
        fig_inv, ax_inv = plt.subplots(refwidth=2.6, refaspect=1)
        ax_inv.format(xlim=(0.0, 1.0), ylim=(0.0, 1.0), grid=False)
        p_inv = cls(
            path=MPath(line, [MPath.MOVETO, MPath.LINETO]),
            arrowstyle="-|>",
            color="#dd2233",
            linewidth=3.0,
            mutation_scale=22.0,
            shrinkA=0.0,
            shrinkB=0.0,
            visible=False,
        )
        ax_inv.add_patch(p_inv)
        assert _red_pixel_mask(_png_rgba(fig_inv)).sum() == 0
        p_inv.set_visible(True)
        assert _red_pixel_mask(_png_rgba(fig_inv)).sum() > 120

    def test_blocker4_transformed_multi_subpath_arrow_keeps_shaft_after_limits_change(
        self,
    ) -> None:
        path = MPath(
            [(0.1, 0.5), (0.3, 0.5), (0.7, 0.5), (0.9, 0.5)],
            [MPath.MOVETO, MPath.LINETO, MPath.MOVETO, MPath.LINETO],
        )
        for style in ("<->", "-"):
            fig, ax = plt.subplots(refwidth=2.6, refaspect=1)
            ax.format(xlim=(0.0, 1.0), ylim=(0.0, 1.0), grid=False)
            ax.add_patch(
                mpatches.FancyArrowPatch(
                    path=path,
                    transform=ax.transAxes,
                    arrowstyle=style,
                    mutation_scale=22.0,
                    color="#dd2233",
                    linewidth=3.0,
                    shrinkA=0.0,
                    shrinkB=0.0,
                )
            )
            ax.format(xlim=(10.0, 20.0), ylim=(10.0, 20.0), grid=False)
            png = _png_rgba(fig)
            rm = _red_pixel_mask(png)
            mid = png.shape[1] // 2
            assert rm[:, mid - 8 : mid + 8].sum() == 0
            assert rm[:, : mid - 8].sum() > 40
            assert rm[:, mid + 8 :].sum() > 40

    def test_blocker5_first_and_second_exports_identical_when_data_collection_mutates(
        self,
    ) -> None:
        line = [(0.1, 0.5), (0.9, 0.5)]

        # Case A: data LineCollection mutated via set_segments
        fig_a, ax_a = plt.subplots(refwidth=2.6, refaspect=1)
        ax_a.format(grid=False)
        ax_a.add_collection(
            LineCollection(
                [line], colors="#dd2233", linewidths=4.0, transform=ax_a.transAxes
            )
        )
        data_a = LineCollection(
            [[(0.0, 0.0), (1.0, 1.0)]], colors="#2255dd", linewidths=2.0
        )
        ax_a.add_collection(data_a)
        data_a.set_segments([[(20.0, 20.0), (30.0, 30.0)]])

        svg_a1 = fig_a.to_svg()
        png_a1_bytes = fig_a.to_png(dpi=96)
        svg_a2 = fig_a.to_svg()
        png_a2_bytes = fig_a.to_png(dpi=96)
        assert svg_a1 == svg_a2
        assert png_a1_bytes == png_a2_bytes
        arr_a1 = np.asarray(Image.open(io.BytesIO(png_a1_bytes)).convert("RGBA"))
        assert _red_pixel_mask(arr_a1).sum() > 200

        # Case B: data LineCollection hidden via set_visible(False) while another series sets bounds
        fig_b, ax_b = plt.subplots(refwidth=2.6, refaspect=1)
        ax_b.format(grid=False)
        ax_b.add_collection(
            LineCollection(
                [line], colors="#dd2233", linewidths=4.0, transform=ax_b.transAxes
            )
        )
        data_b = LineCollection(
            [[(0.0, 0.0), (1.0, 1.0)]], colors="#2255dd", linewidths=2.0
        )
        ax_b.add_collection(data_b)
        ax_b.plot([20.0, 30.0], [20.0, 30.0], color="#16a34a")
        data_b.set_visible(False)

        svg_b1 = fig_b.to_svg()
        png_b1_bytes = fig_b.to_png(dpi=96)
        svg_b2 = fig_b.to_svg()
        png_b2_bytes = fig_b.to_png(dpi=96)
        assert svg_b1 == svg_b2
        assert png_b1_bytes == png_b2_bytes
        arr_b1 = np.asarray(Image.open(io.BytesIO(png_b1_bytes)).convert("RGBA"))
        assert _red_pixel_mask(arr_b1).sum() > 200

    def test_gap6_repeated_ax_text_is_o1_with_single_metadata_seed(self) -> None:
        fig, ax = plt.subplots()
        real_handle = fig._handle
        meta_calls = 0
        to_json_calls = 0

        class _CountingHandle:
            def __init__(self, raw: Any) -> None:
                self._raw = raw

            def spec_meta_json(self) -> str:
                nonlocal meta_calls
                meta_calls += 1
                return self._raw.spec_meta_json()

            def to_json(self) -> str:
                nonlocal to_json_calls
                to_json_calls += 1
                return self._raw.to_json()

            def __getattr__(self, name: str) -> Any:
                return getattr(self._raw, name)

        proxy = _CountingHandle(real_handle)
        fig._handle = proxy
        ax._handle = proxy
        for i in range(400):
            ax.text(0.1, 0.2, f"L{i}")
        assert meta_calls <= 1
        assert to_json_calls == 0

        # Mutating the last proxy still maps cleanly to annotation slot 399.
        ax.texts[-1].set_text("TailMutated")
        svg = fig.to_svg()
        assert "TailMutated" in svg

    def test_gap7_line_collection_explicit_none_color_draws_nothing(self) -> None:
        segs = [[(0.1, y), (0.9, y)] for y in (0.2, 0.5, 0.8)]
        fig, ax = plt.subplots(refwidth=2.6, refaspect=1)
        ax.format(xlim=(0.0, 1.0), ylim=(0.0, 1.0), grid=False)
        lc = LineCollection(segs, colors="none", linewidths=4.0)
        ax.add_collection(lc)
        svg = fig.to_svg()
        png = _png_rgba(fig)
        assert "#1f77b4" not in svg
        assert _blue_pixel_mask(png).sum() == 0

        # Post-add set_color("none") hides previously blue strokes.
        fig2, ax2 = plt.subplots(refwidth=2.6, refaspect=1)
        ax2.format(xlim=(0.0, 1.0), ylim=(0.0, 1.0), grid=False)
        lc2 = LineCollection(segs, colors="#2255dd", linewidths=4.0)
        ax2.add_collection(lc2)
        assert _blue_pixel_mask(_png_rgba(fig2)).sum() > 200
        lc2.set_color("none")
        assert _blue_pixel_mask(_png_rgba(fig2)).sum() == 0

    def test_gap8_blended_text_position_round_trip(self) -> None:
        fig, ax = plt.subplots(refwidth=2.6, refaspect=1)
        ax.format(xlim=(0.0, 100.0), ylim=(0.0, 100.0), grid=False)
        t = ax.text(
            50.0, 0.5, "Blend", transform=ax.get_xaxis_transform(), color="#dd2233"
        )
        assert t.get_position() == pytest.approx((50.0, 0.5))
        svg_before = fig.to_svg()
        png_before = _png_rgba(fig)
        assert _red_pixel_mask(png_before).sum() > 20

        t.set_position(t.get_position())
        assert t.get_position() == pytest.approx((50.0, 0.5))
        svg_after = fig.to_svg()
        png_after = _png_rgba(fig)
        assert svg_after == svg_before
        assert np.array_equal(png_after, png_before)

    def test_gap9_fig_text_with_axes_data_transform_remove_clears_fig_texts(
        self,
    ) -> None:
        fig, ax = plt.subplots(refwidth=2.6, refaspect=1)
        ax.format(xlim=(0.0, 1.0), ylim=(0.0, 1.0), grid=False)
        tf = fig.text(0.4, 0.4, "FigureData", transform=ax.transData, color="#dd2233")
        assert tf in fig.texts
        tf.remove()
        assert tf not in fig.texts
        assert tf not in ax.texts
        assert "FigureData" not in fig.to_svg()

    def test_gap10_hollow_path_arrowhead_leaves_center_unfilled(self) -> None:
        line = [(0.1, 0.5), (0.9, 0.5)]
        fig_hollow, ax_hollow = plt.subplots(refwidth=2.6, refaspect=1)
        ax_hollow.format(xlim=(0.0, 1.0), ylim=(0.0, 1.0), grid=False)
        ax_hollow.add_patch(
            mpatches.FancyArrowPatch(
                path=MPath(line),
                arrowstyle="-|>",
                mutation_scale=45.0,
                edgecolor="#dd2233",
                facecolor="none",
                linewidth=2.0,
                shrinkA=0.0,
                shrinkB=0.0,
            )
        )
        fig_filled, ax_filled = plt.subplots(refwidth=2.6, refaspect=1)
        ax_filled.format(xlim=(0.0, 1.0), ylim=(0.0, 1.0), grid=False)
        ax_filled.add_patch(
            mpatches.FancyArrowPatch(
                path=MPath(line),
                arrowstyle="-|>",
                mutation_scale=45.0,
                edgecolor="#dd2233",
                facecolor="#dd2233",
                linewidth=2.0,
                shrinkA=0.0,
                shrinkB=0.0,
            )
        )
        svg_h = fig_hollow.to_svg()
        assert 'fill="none"' in svg_h or 'fill-opacity="0"' in svg_h
        red_hollow = int(_red_pixel_mask(_png_rgba(fig_hollow)).sum())
        red_filled = int(_red_pixel_mask(_png_rgba(fig_filled)).sum())
        assert red_hollow > 80
        assert red_filled > red_hollow + 100

    def test_gap11_simple_arrowstyle_honors_tail_width(self) -> None:
        curve = MPath(
            [(0.1, 0.2), (0.5, 0.95), (0.9, 0.2)],
            [MPath.MOVETO, MPath.CURVE3, MPath.CURVE3],
        )
        fig_thin, ax_thin = plt.subplots(refwidth=2.6, refaspect=1)
        ax_thin.format(xlim=(0.0, 1.0), ylim=(0.0, 1.0), grid=False)
        ax_thin.add_patch(
            mpatches.FancyArrowPatch(
                path=curve,
                arrowstyle="simple,tail_width=0.1",
                mutation_scale=30.0,
                color="#dd2233",
            )
        )
        fig_wide, ax_wide = plt.subplots(refwidth=2.6, refaspect=1)
        ax_wide.format(xlim=(0.0, 1.0), ylim=(0.0, 1.0), grid=False)
        ax_wide.add_patch(
            mpatches.FancyArrowPatch(
                path=curve,
                arrowstyle="simple,tail_width=0.8",
                mutation_scale=30.0,
                color="#dd2233",
            )
        )
        assert fig_thin.to_svg() != fig_wide.to_svg()
        red_thin = int(_red_pixel_mask(_png_rgba(fig_thin)).sum())
        red_wide = int(_red_pixel_mask(_png_rgba(fig_wide)).sum())
        assert red_wide > 3 * red_thin

    def test_gap12_native_fancy_arrow_rejects_ambiguous_path_and_endpoints(
        self,
    ) -> None:
        p = MPath([(0.1, 0.5), (0.9, 0.5)])
        with pytest.raises(ValueError, match="not both"):
            plt.FancyArrowPatch((0.0, 0.0), (1.0, 1.0), path=p)
        with pytest.raises(ValueError, match="not both"):
            plt.FancyArrowPatch((0.0, 0.0), path=p)
        with pytest.raises(ValueError, match="requires either"):
            plt.FancyArrowPatch((0.0, 0.0))

    def test_gap13_initial_text_visible_false_and_later_reveal(self) -> None:
        fig, ax = plt.subplots(refwidth=2.6, refaspect=1)
        ax.format(xlim=(0.0, 1.0), ylim=(0.0, 1.0), grid=False)
        t = ax.text(0.3, 0.5, "HiddenInit", color="#dd2233", visible=False)
        assert not t.get_visible()
        assert "HiddenInit" not in fig.to_svg()
        assert _red_pixel_mask(_png_rgba(fig)).sum() == 0

        t.set_visible(True)
        assert t.get_visible()
        assert "HiddenInit" in fig.to_svg()
        assert _red_pixel_mask(_png_rgba(fig)).sum() > 20

    @pytest.mark.parametrize("owner_kind", ["axes", "figure"])
    def test_rejected_annotation_does_not_shift_subsequent_label_indices(
        self, owner_kind: str
    ) -> None:
        fig, ax = plt.subplots(refwidth=2.6, refaspect=1)
        ax.format(xlim=(0.0, 1.0), ylim=(0.0, 1.0), grid=False)
        owner: Any = ax if owner_kind == "axes" else fig

        with pytest.raises(ValueError):
            owner.text(0.1, 0.3, "Invalid", color="xyz-bad")

        first = owner.text(0.2, 0.3, "First", color="#dd2233")
        owner.text(0.6, 0.7, "Second", color="#2255dd")
        first.set_text("Corrected")

        svg = fig.to_svg()
        png = _png_rgba(fig)
        assert "Corrected" in svg
        assert "Second" in svg
        assert "First" not in svg
        assert "Invalid" not in svg
        # Red "Corrected" and blue "Second" must both render visibly in PNG.
        assert _red_pixel_mask(png).sum() > 30
        assert _blue_pixel_mask(png).sum() > 30

    def test_removed_proxy_after_flush_and_fig_text_axes_transform_survive_cla(
        self,
    ) -> None:
        # Case A: old.remove() -> flush save -> ax.cla() -> new -> save -> old.set_text("Again") -> save
        fig1, ax1 = plt.subplots(refwidth=2.6, refaspect=1)
        ax1.format(xlim=(0.0, 1.0), ylim=(0.0, 1.0), grid=False)
        old1 = ax1.text(0.2, 0.2, "Old", color="#dd2233")
        old1.remove()
        _ = fig1.to_svg()
        _ = _png_rgba(fig1)

        ax1.cla()
        ax1.format(xlim=(0.0, 1.0), ylim=(0.0, 1.0), grid=False)
        new1 = ax1.text(0.5, 0.5, "Replacement", color="#2255dd")
        svg_before = fig1.to_svg()
        png_before = _png_rgba(fig1)
        assert "Replacement" in svg_before
        assert _blue_pixel_mask(png_before).sum() > 30

        old1.set_text("Again")
        svg_after = fig1.to_svg()
        png_after = _png_rgba(fig1)
        assert new1.get_text() == "Replacement"
        assert "Replacement" in svg_after
        assert "Again" not in svg_after
        assert svg_after == svg_before
        assert np.array_equal(png_after, png_before)

        # Case B: old = fig.text(..., transform=ax.transAxes) -> ax.cla() -> new -> old.set_text("Stale")
        fig2, ax2 = plt.subplots(refwidth=2.6, refaspect=1)
        ax2.format(xlim=(0.0, 1.0), ylim=(0.0, 1.0), grid=False)
        old2 = fig2.text(0.2, 0.2, "Original", transform=ax2.transAxes, color="#dd2233")
        ax2.cla()
        ax2.format(xlim=(0.0, 1.0), ylim=(0.0, 1.0), grid=False)
        ax2.text(0.5, 0.5, "Replacement", color="#2255dd")
        old2.set_text("Stale")

        svg2 = fig2.to_svg()
        png2 = _png_rgba(fig2)
        assert "Replacement" in svg2
        assert "Stale" not in svg2
        assert "Original" not in svg2
        assert _blue_pixel_mask(png2).sum() > 30
        assert _red_pixel_mask(png2).sum() == 0

    @pytest.mark.parametrize("cls", [mpatches.FancyArrowPatch, plt.FancyArrowPatch])
    def test_reveal_initially_invisible_path_arrow_on_autolim_matches_control(
        self, cls: Any
    ) -> None:
        line_path = MPath([(0.1, 0.5), (0.9, 0.5)], [MPath.MOVETO, MPath.LINETO])

        # Fresh visible control on autoscaled axes
        fig_ctrl, ax_ctrl = plt.subplots(refwidth=2.6, refaspect=1)
        ax_ctrl.add_patch(
            cls(
                path=line_path,
                arrowstyle="-|>",
                mutation_scale=22.0,
                color="#dd2233",
                linewidth=2.0,
                shrinkA=0.0,
                shrinkB=0.0,
                visible=True,
            )
        )
        svg_ctrl = fig_ctrl.to_svg()
        png_ctrl = _png_rgba(fig_ctrl)

        # Initially invisible arrow -> save hidden -> reveal -> first & second saves
        fig, ax = plt.subplots(refwidth=2.6, refaspect=1)
        p = cls(
            path=line_path,
            arrowstyle="-|>",
            mutation_scale=22.0,
            color="#dd2233",
            linewidth=2.0,
            shrinkA=0.0,
            shrinkB=0.0,
            visible=False,
        )
        ax.add_patch(p)
        assert _red_pixel_mask(_png_rgba(fig)).sum() == 0

        p.set_visible(True)
        svg_first = fig.to_svg()
        png_first = _png_rgba(fig)
        svg_second = fig.to_svg()
        png_second = _png_rgba(fig)

        assert svg_first == svg_second
        assert np.array_equal(png_first, png_second)
        assert svg_first == svg_ctrl
        assert np.array_equal(png_first, png_ctrl)

    @pytest.mark.parametrize(
        ("transform_kind", "limits_kw"),
        [
            ("xaxis", {"ylim": (10.0, 20.0)}),
            ("yaxis", {"xlim": (10.0, 20.0)}),
        ],
    )
    def test_blended_text_mutations_after_limits_change_and_intervening_export(
        self, transform_kind: str, limits_kw: dict[str, tuple[float, float]]
    ) -> None:
        def _make_fig(visible: bool = True) -> tuple[plt.Figure, plt.Axes, _TextProxy]:
            fig, ax = plt.subplots(refwidth=2.6, refaspect=1)
            ax.format(xlim=(0.0, 1.0), ylim=(0.0, 1.0), grid=False)
            tf = (
                ax.get_xaxis_transform()
                if transform_kind == "xaxis"
                else ax.get_yaxis_transform()
            )
            txt = ax.text(
                0.5,
                0.5,
                "Original",
                color="#dd2233",
                transform=tf,
                visible=visible,
            )
            ax.format(**limits_kw)
            return fig, ax, txt

        # 1. set_text after intervening export (SVG and PNG)
        fig_st, _, t_st = _make_fig(visible=True)
        svg_before = fig_st.to_svg()
        png_before = _png_rgba(fig_st)
        assert "Original" in svg_before
        assert _red_pixel_mask(png_before).sum() > 20

        t_st.set_text("Changed")
        svg_after = fig_st.to_svg()
        png_after = _png_rgba(fig_st)
        assert "Changed" in svg_after
        assert "Original" not in svg_after
        assert svg_after != svg_before
        assert _changed_pixels(png_before, png_after) > 20

        # 2. remove() after intervening export (SVG and PNG)
        fig_rm, ax_rm, t_rm = _make_fig(visible=True)
        assert "Original" in fig_rm.to_svg()
        assert _red_pixel_mask(_png_rgba(fig_rm)).sum() > 20

        t_rm.remove()
        assert t_rm not in ax_rm.texts
        assert "Original" not in fig_rm.to_svg()
        assert _red_pixel_mask(_png_rgba(fig_rm)).sum() == 0

        # 3. visible=False -> intervening export -> set_visible(True) (SVG and PNG)
        fig_vis, _, t_vis = _make_fig(visible=False)
        assert "Original" not in fig_vis.to_svg()
        assert _red_pixel_mask(_png_rgba(fig_vis)).sum() == 0

        t_vis.set_visible(True)
        assert "Original" in fig_vis.to_svg()
        assert _red_pixel_mask(_png_rgba(fig_vis)).sum() > 20

    def test_blended_text_never_rebinds_onto_matching_sibling_after_limits_change(
        self,
    ) -> None:
        # Fresh control with red "Changed" at blended (0.5, 0.5) -> data (0.5, 1.0)
        # and blue "Original" at data (0.5, 0.5).
        fig_ctrl, ax_ctrl = plt.subplots(refwidth=2.6, refaspect=1)
        ax_ctrl.format(xlim=(0.0, 1.0), ylim=(0.0, 2.0), grid=False)
        ax_ctrl.text(
            0.5,
            0.5,
            "Changed",
            color="#dd2233",
            transform=ax_ctrl.get_xaxis_transform(),
        )
        ax_ctrl.text(0.5, 0.5, "Original", color="#2255dd")
        svg_ctrl = fig_ctrl.to_svg()
        png_ctrl = _png_rgba(fig_ctrl)

        fig, ax = plt.subplots(refwidth=2.6, refaspect=1)
        ax.format(xlim=(0.0, 1.0), ylim=(0.0, 1.0), grid=False)
        red_blended = ax.text(
            0.5,
            0.5,
            "Original",
            color="#dd2233",
            transform=ax.get_xaxis_transform(),
        )
        ax.text(0.5, 0.5, "Original", color="#2255dd")
        ax.format(ylim=(0.0, 2.0))
        _ = fig.to_svg()
        _ = _png_rgba(fig)

        red_blended.set_text("Changed")
        svg_after = fig.to_svg()
        png_after = _png_rgba(fig)
        assert "Changed" in svg_after
        assert "Original" in svg_after
        assert svg_after == svg_ctrl
        assert np.array_equal(png_after, png_ctrl)
