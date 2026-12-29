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
