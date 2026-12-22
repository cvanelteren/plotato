"""Regression tests for PR #36 (perturb parity fixes and embed HTML sharing)."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

import plotato as plt


def _render_cpu_png_array(fig: plt.Figure, path: Path, dpi: int = 100) -> np.ndarray:
    fig.save(path, dpi=dpi, backend="cpu")
    return np.asarray(Image.open(path).convert("RGBA"))


class TestFortranContiguous2DArrays:
    """Fortran-order `.T` arrays must match C-contiguous `np.ascontiguousarray(z.T)`."""

    @pytest.mark.parametrize("method", ["pcolormesh", "contour", "contourf", "imshow"])
    def test_fortran_transposed_2d_matches_c_contiguous(
        self, method: str, tmp_path: Path
    ) -> None:
        base = np.arange(20, dtype=np.float64).reshape(4, 5)
        z_f = base.T  # shape (5, 4), Fortran-contiguous, NOT C-contiguous
        assert z_f.flags["F_CONTIGUOUS"]
        assert not z_f.flags["C_CONTIGUOUS"]
        z_c = np.ascontiguousarray(z_f)
        assert z_c.flags["C_CONTIGUOUS"]

        fig_f, ax_f = plt.subplots(figsize=(3.2, 2.8))
        fig_c, ax_c = plt.subplots(figsize=(3.2, 2.8))
        if method in ("contour", "contourf"):
            getattr(ax_f, method)(z_f, levels=6, cmap="Viridis")
            getattr(ax_c, method)(z_c, levels=6, cmap="Viridis")
        else:
            getattr(ax_f, method)(z_f, cmap="Viridis")
            getattr(ax_c, method)(z_c, cmap="Viridis")

        assert fig_f.to_json() == fig_c.to_json()
        assert fig_f.to_svg() == fig_c.to_svg()

        arr_f = _render_cpu_png_array(fig_f, tmp_path / f"{method}_f.png")
        arr_c = _render_cpu_png_array(fig_c, tmp_path / f"{method}_c.png")
        assert np.array_equal(arr_f, arr_c)

    def test_pcolormesh_transpose_flag_matches_contiguous(self) -> None:
        base = np.arange(20, dtype=np.float64).reshape(4, 5)
        fig_t, ax_t = plt.subplots()
        fig_c, ax_c = plt.subplots()
        ax_t.pcolormesh(base, transpose=True, cmap="Fire")
        ax_c.pcolormesh(np.ascontiguousarray(base.T), cmap="Fire")
        assert fig_t.to_json() == fig_c.to_json()


class TestTickParamsAndTickMinor:
    """`tick_params(which='minor', length=0)`, `format(tickminor=False)`, and False side flags."""

    def test_tick_params_minor_length_zero_preserves_major_and_disables_minor(
        self,
    ) -> None:
        fig, ax = plt.subplots()
        ax.plot([0, 1, 2], [0, 2, 1])
        ax.format(ticklen=5.5)
        ax.tick_params(axis="both", which="minor", length=0)

        cfg = json.loads(fig.to_json())["axes"][0]["config"]
        assert cfg["minor_ticks_x"] is False
        assert cfg["minor_ticks_y"] is False
        assert cfg["xtick_minor_len_pt"] == pytest.approx(0.0)
        assert cfg["ytick_minor_len_pt"] == pytest.approx(0.0)
        assert cfg["xtick_len_pt"] == pytest.approx(5.5)
        assert cfg["ytick_len_pt"] == pytest.approx(5.5)

    def test_tick_params_minor_positive_length_sets_minor_only(self) -> None:
        fig, ax = plt.subplots()
        ax.plot([0, 1, 2], [0, 2, 1])
        ax.format(ticklen=6.0)
        ax.tick_params(axis="x", which="minor", length=2.25)

        cfg = json.loads(fig.to_json())["axes"][0]["config"]
        assert cfg["minor_ticks_x"] is True
        assert cfg["xtick_minor_len_pt"] == pytest.approx(2.25)
        assert cfg["xtick_len_pt"] == pytest.approx(6.0)

    def test_format_tickminor_kwarg_and_per_axis_override(self) -> None:
        fig, axs = plt.subplots(1, 2)
        axs[0].plot([0, 1], [0, 1])
        axs[0].format(tickminor=False)
        axs[1].plot([0, 1], [0, 1])
        axs[1].format(tickminor=False, xtickminor=True)

        spec = json.loads(fig.to_json())
        cfg0 = spec["axes"][0]["config"]
        cfg1 = spec["axes"][1]["config"]
        assert cfg0["minor_ticks_x"] is False
        assert cfg0["minor_ticks_y"] is False
        assert cfg1["minor_ticks_x"] is True
        assert cfg1["minor_ticks_y"] is False

    def test_tick_params_false_side_flags(self) -> None:
        fig, ax = plt.subplots()
        ax.plot([0, 5], [0, 5])
        ax.tick_params(left=False, labelbottom=False)

        cfg = json.loads(fig.to_json())["axes"][0]["config"]
        assert cfg["ytick_loc"] == "Neither"
        assert cfg["xtick_label_loc"] == "Neither"
        assert ax._is_ticklabel_on("bottom") is False
        assert "<svg" in fig.to_svg()

    def test_tick_params_bottom_false_with_length_hides_ticks(self) -> None:
        fig, ax = plt.subplots()
        ax.plot([0, 5], [0, 5])
        ax.tick_params(axis="x", bottom=False, length=5)

        cfg = json.loads(fig.to_json())["axes"][0]["config"]
        assert cfg["xtick_loc"] == "Neither"
        assert cfg["xtick_len_pt"] == pytest.approx(5.0)
        lay = json.loads(fig.layout_json())["axes"][0]
        assert lay.get("xtick_loc") == "Neither" or lay.get("xtick_len_pt", 0.0) == 0.0

    def test_tick_params_hide_then_reenable_preserves_custom_xticklabels(self) -> None:
        fig, ax = plt.subplots()
        ax.plot([0, 1, 2], [0, 1, 2])
        ax.set_xticks([0, 1, 2])
        ax.set_xticklabels(["Alpha", "Beta", "Gamma"])

        ax.tick_params(axis="x", labelbottom=False)
        svg_hidden = fig.to_svg()
        assert "Alpha" not in svg_hidden
        assert "Beta" not in svg_hidden
        assert "Gamma" not in svg_hidden

        ax.tick_params(axis="x", labelbottom=True)
        svg_shown = fig.to_svg()
        assert "Alpha" in svg_shown
        assert "Beta" in svg_shown
        assert "Gamma" in svg_shown

    def test_tick_params_minor_labelbottom_false_does_not_hide_major_labels(
        self,
    ) -> None:
        fig, ax = plt.subplots()
        ax.plot([0, 1, 2], [0, 1, 2])
        ax.set_xticks([0, 1, 2])
        ax.set_xticklabels(["X0", "X1", "X2"])
        ax.tick_params(axis="x", which="minor", labelbottom=False)

        svg = fig.to_svg()
        assert "X0" in svg and "X1" in svg and "X2" in svg
        assert ax._is_ticklabel_on("bottom") is True

    def test_tick_params_labeltop_and_labelbottom_both_and_top_only(self) -> None:
        # Both top and bottom tick labels visible
        fig_both, ax_both = plt.subplots()
        ax_both.plot([0, 10], [0, 10])
        ax_both.format(xlim=(0, 10), ylim=(0, 10), xticks=[0, 5, 10])
        ax_both.tick_params(axis="x", labeltop=True, labelbottom=True)

        cfg_both = json.loads(fig_both.to_json())["axes"][0]["config"]
        assert cfg_both["xtick_label_loc"] == "Both"
        svg_both = fig_both.to_svg()
        # Tick label "5" appears on top, bottom, and y-axis (>= 3 occurrences or >= 2 distinct y coords for x)
        lay_both = json.loads(fig_both.layout_json())["axes"][0]
        pb_both = lay_both["plot_box"]
        text_y_re = re.compile(r'<text[^>]*\by="([^"]+)"[^>]*>5</text>')
        ys_both = [float(m.group(1)) for m in text_y_re.finditer(svg_both)]
        assert any(y < pb_both["y"] for y in ys_both), (
            f"Expected top label < {pb_both['y']}, got {ys_both}"
        )
        assert any(y > pb_both["y"] + pb_both["height"] for y in ys_both), (
            f"Expected bottom label > {pb_both['y'] + pb_both['height']}, got {ys_both}"
        )

        # Top only (labelbottom=False)
        fig_top, ax_top = plt.subplots()
        ax_top.plot([0, 10], [0, 10])
        ax_top.format(xlim=(0, 10), ylim=(0, 10), xticks=[0, 5, 10])
        ax_top.tick_params(axis="x", labeltop=True, labelbottom=False)

        cfg_top = json.loads(fig_top.to_json())["axes"][0]["config"]
        assert cfg_top["xtick_label_loc"] == "Top"
        svg_top = fig_top.to_svg()
        lay_top = json.loads(fig_top.layout_json())["axes"][0]
        pb_top = lay_top["plot_box"]
        ys_top = [float(m.group(1)) for m in text_y_re.finditer(svg_top)]
        assert any(y < pb_top["y"] for y in ys_top), (
            f"Expected top label < {pb_top['y']}, got {ys_top}"
        )
        assert not any(y > pb_top["y"] + pb_top["height"] for y in ys_top), (
            f"Unexpected bottom label > {pb_top['y'] + pb_top['height']} in {ys_top}"
        )

    def test_rc_tick_minor_size_merges_into_theme_overrides(self) -> None:
        old_x = plt.rc["xtick.minor.size"]
        old_y = plt.rc["ytick.minor.size"]
        try:
            plt.rc["xtick.minor.size"] = 3.25
            plt.rc["ytick.minor.size"] = 3.25
            overrides = plt.rc.to_theme_override()
            assert overrides.get("tick_minor_size") == pytest.approx(3.25)
            fig, ax = plt.subplots()
            ax.plot([0, 1], [0, 1])
            assert "<svg" in fig.to_svg()
        finally:
            plt.rc["xtick.minor.size"] = old_x
            plt.rc["ytick.minor.size"] = old_y


class TestReversedLimitsAndPartialBounds:
    """Reversed `ylim=(hi, lo)` / `xlim=(hi, lo)` invert axes and ascending bounds reset them."""

    def test_reversed_ylim_and_set_ylim_invert_and_uninvert(self) -> None:
        fig, ax = plt.subplots()
        ax.plot([0, 1, 2], [1, 5, 9])

        ax.format(ylim=(10, 0))
        assert ax.yaxis_inverted() is True
        assert ax.get_ylim() == (10.0, 0.0)
        cfg = json.loads(fig.to_json())["axes"][0]["config"]
        assert cfg["invert_y"] is True
        assert cfg["ylim"] == [0.0, 10.0]

        ax.set_ylim(0, 10)
        assert ax.yaxis_inverted() is False
        assert ax.get_ylim() == (0.0, 10.0)
        cfg = json.loads(fig.to_json())["axes"][0]["config"]
        assert cfg["invert_y"] is False
        assert cfg["ylim"] == [0.0, 10.0]

        ax.set_ylim(10, 0)
        assert ax.yaxis_inverted() is True
        assert ax.get_ylim() == (10.0, 0.0)
        cfg = json.loads(fig.to_json())["axes"][0]["config"]
        assert cfg["invert_y"] is True

        ax.format(ylim=(0, 10))
        assert ax.yaxis_inverted() is False
        assert ax.get_ylim() == (0.0, 10.0)

    def test_reversed_xlim_and_set_xlim_invert_and_uninvert(self) -> None:
        fig, ax = plt.subplots()
        ax.plot([0, 2, 5], [0, 1, 2])

        ax.format(xlim=(5, 0))
        assert ax.xaxis_inverted() is True
        assert ax.get_xlim() == (5.0, 0.0)
        cfg = json.loads(fig.to_json())["axes"][0]["config"]
        assert cfg["invert_x"] is True
        assert cfg["xlim"] == [0.0, 5.0]

        ax.set_xlim(0, 5)
        assert ax.xaxis_inverted() is False
        assert ax.get_xlim() == (0.0, 5.0)

        ax.set_xlim(5, 0)
        assert ax.xaxis_inverted() is True
        assert ax.get_xlim() == (5.0, 0.0)

    def test_partial_none_bounds_in_format_and_setters(self) -> None:
        _fig, ax = plt.subplots()
        ax.plot([1, 4], [2, 8])
        ax.format(xlim=(None, 5.0), ylim=(0.0, None))
        xlo, xhi = ax.get_xlim()
        ylo, yhi = ax.get_ylim()
        assert xhi == pytest.approx(5.0)
        assert xlo < xhi
        assert ylo == pytest.approx(0.0)
        assert yhi > ylo

        ax.set_xlim((None, 6.0))
        assert ax.get_xlim()[1] == pytest.approx(6.0)
        ax.set_ylim((None, 12.0))
        assert ax.get_ylim()[1] == pytest.approx(12.0)

    def test_partial_none_after_inverted_ylim_resolves_against_displayed_limits(
        self,
    ) -> None:
        fig, ax = plt.subplots()
        ax.plot([0, 1], [10, 50])
        ax.set_ylim(100, 1)
        assert ax.get_ylim() == (100.0, 1.0)
        assert ax.yaxis_inverted() is True

        ax.format(ylim=(None, 2))
        assert ax.get_ylim() == (100.0, 2.0)
        assert ax.yaxis_inverted() is True
        cfg = json.loads(fig.to_json())["axes"][0]["config"]
        assert cfg["invert_y"] is True
        assert cfg["ylim"] == [2.0, 100.0]

    def test_ascending_set_ylim_resets_imshow_inversion(self) -> None:
        fig, ax = plt.subplots()
        ax.imshow(np.arange(16, dtype=np.float64).reshape(4, 4))
        assert ax.yaxis_inverted() is True

        ax.set_ylim(0, 10)
        assert ax.yaxis_inverted() is False
        assert ax.get_ylim() == (0.0, 10.0)
        cfg = json.loads(fig.to_json())["axes"][0]["config"]
        assert cfg["invert_y"] is False

    def test_from_json_preserves_inverted_get_ylim_and_get_xlim(self) -> None:
        fig, ax = plt.subplots()
        ax.plot([0, 5], [0, 10])
        ax.set_xlim(5, 0)
        ax.set_ylim(10, 0)

        restored = plt.Figure.from_json(fig.to_json())
        r_ax = restored.axes[0]
        assert r_ax.xaxis_inverted() is True
        assert r_ax.yaxis_inverted() is True
        assert r_ax.get_xlim() == (5.0, 0.0)
        assert r_ax.get_ylim() == (10.0, 0.0)


class TestExtendedMarkers:
    """Filled `X`/`P` and extended Matplotlib marker shapes render cleanly across backends."""

    def test_filled_x_marker_with_white_face_black_edge_has_visible_ink(
        self, tmp_path: Path
    ) -> None:
        fig, ax = plt.subplots(figsize=(3.0, 2.5))
        ax.plot(
            [1.0, 2.0, 3.0],
            [1.0, 2.0, 1.5],
            linestyle="none",
            marker="X",
            markersize=14,
            mfc="white",
            mec="black",
            mew=1.5,
        )
        ax.format(xlim=(0.0, 4.0), ylim=(0.0, 3.0), spines="none", xticks=[], yticks=[])

        svg = fig.to_svg()
        assert "<svg" in svg
        png_path = tmp_path / "marker_X.png"
        arr = _render_cpu_png_array(fig, png_path, dpi=120)
        # Count dark non-white pixels rendered by the black edge of the filled X markers
        dark_pixels = int(
            np.count_nonzero(
                (arr[:, :, 0] < 80)
                & (arr[:, :, 1] < 80)
                & (arr[:, :, 2] < 80)
                & (arr[:, :, 3] > 200)
            )
        )
        assert dark_pixels > 40

    def test_all_new_markers_render_svg_pdf_and_cpu_png(self, tmp_path: Path) -> None:
        markers = ["X", "P", ">", "<", "p", ".", ",", "1", "2", "3", "4", "8"]
        fig, ax = plt.subplots(figsize=(5.5, 3.0))
        for idx, mk in enumerate(markers):
            ax.plot(
                [idx, idx + 0.4],
                [1.0, 2.0],
                marker=mk,
                markersize=8,
                mfc="#ffffff",
                mec="#111111",
                label=mk,
            )

        svg = fig.to_svg()
        assert "<svg" in svg
        pdf = fig.to_pdf()
        assert pdf.startswith(b"%PDF-")
        png_path = tmp_path / "all_markers.png"
        arr = _render_cpu_png_array(fig, png_path, dpi=100)
        assert arr.shape[0] > 50 and arr.shape[1] > 50

    @pytest.mark.parametrize("mk", ["1", "2", "3", "4"])
    def test_tri_markers_with_white_face_black_edge_render_visible_ink(
        self, mk: str, tmp_path: Path
    ) -> None:
        fig, ax = plt.subplots(figsize=(3.0, 2.5))
        ax.plot(
            [1.0, 2.0, 3.0],
            [1.0, 2.0, 1.5],
            linestyle="none",
            marker=mk,
            markersize=14,
            mfc="white",
            mec="black",
            mew=1.5,
        )
        ax.format(xlim=(0.0, 4.0), ylim=(0.0, 3.0), spines="none", xticks=[], yticks=[])

        svg = fig.to_svg()
        assert "<svg" in svg
        assert 'stroke="#000000"' in svg.lower() or 'stroke="rgb(0,0,0)"' in svg.lower()

        arr = _render_cpu_png_array(fig, tmp_path / f"marker_tri_{mk}.png", dpi=120)
        dark_pixels = int(
            np.count_nonzero(
                (arr[:, :, 0] < 80)
                & (arr[:, :, 1] < 80)
                & (arr[:, :, 2] < 80)
                & (arr[:, :, 3] > 200)
            )
        )
        assert dark_pixels > 20

    def test_positional_format_strings_for_new_markers(self) -> None:
        fig, ax = plt.subplots()
        x = [0.0, 1.0, 2.0]
        ax.plot(x, [1.0, 1.5, 2.0], "rX")
        ax.plot(x, [2.0, 2.5, 3.0], "b>")
        ax.plot(x, [3.0, 3.5, 4.0], "k1")

        spec = json.loads(fig.to_json())
        series = spec["axes"][0]["series"]
        assert len(series) == 3
        markers = [s["Line"]["marker"] for s in series]
        assert markers[0] != "None"
        assert markers[1] != "None"
        assert markers[2] != "None"
        assert "<svg" in fig.to_svg()


class TestAnnotateArrowBehavior:
    """`annotate(..., xytext=...)` omits arrows when `arrowprops=None` and clips tails when present."""

    def test_annotate_xytext_without_arrowprops_draws_no_arrow(self) -> None:
        fig, ax = plt.subplots()
        ax.plot([0, 3], [0, 3])
        ax.annotate("hi", xy=(1, 1), xytext=(2, 2))

        spec = json.loads(fig.to_json())
        arrows = [p["Arrow"] for p in spec["axes"][0]["patches"] if "Arrow" in p]
        assert len(arrows) == 0
        assert any(a["text"] == "hi" for a in spec["axes"][0]["annotations"])

        svg = fig.to_svg()
        assert "hi" in svg
        assert "<polygon" not in svg

    def test_annotate_with_arrowprops_clips_arrow_tail_outside_text_bbox(self) -> None:
        fig_txt, ax_txt = plt.subplots(figsize=(4.0, 3.0))
        ax_txt.plot([0, 4], [0, 4])
        ax_txt.format(xlim=(0, 4), ylim=(0, 4))
        ax_txt.annotate(
            "Wide Callout Label",
            xy=(1.0, 1.0),
            xytext=(2.5, 2.5),
            ha="center",
            va="center",
            arrowprops={"arrowstyle": "->", "color": "#cc0000"},
        )

        fig_bare, ax_bare = plt.subplots(figsize=(4.0, 3.0))
        ax_bare.plot([0, 4], [0, 4])
        ax_bare.format(xlim=(0, 4), ylim=(0, 4))
        ax_bare.annotate(
            "",
            xy=(1.0, 1.0),
            xytext=(2.5, 2.5),
            arrowprops={"arrowstyle": "->", "color": "#cc0000"},
        )

        spec_txt = json.loads(fig_txt.to_json())
        arrows_txt = [
            p["Arrow"] for p in spec_txt["axes"][0]["patches"] if "Arrow" in p
        ]
        assert len(arrows_txt) == 1

        svg_txt = fig_txt.to_svg()
        svg_bare = fig_bare.to_svg()
        assert "Wide Callout Label" in svg_txt
        assert "<polygon" in svg_txt

        line_re = re.compile(
            r'<line[^>]*x1="([^"]+)"[^>]*y1="([^"]+)"[^>]*x2="([^"]+)"[^>]*y2="([^"]+)"[^>]*stroke="#cc0000"'
        )
        m_txt = line_re.search(svg_txt)
        m_bare = line_re.search(svg_bare)
        assert m_txt is not None and m_bare is not None
        len_txt = float(
            np.hypot(
                float(m_txt.group(3)) - float(m_txt.group(1)),
                float(m_txt.group(4)) - float(m_txt.group(2)),
            )
        )
        len_bare = float(
            np.hypot(
                float(m_bare.group(3)) - float(m_bare.group(1)),
                float(m_bare.group(4)) - float(m_bare.group(2)),
            )
        )
        # Clipped shaft must be strictly shorter than the unclipped shaft
        assert len_txt < len_bare - 3.0

    def test_annotate_clipping_default_ha_bbox_custom_alpha_and_curved(self) -> None:
        # 1) Default ha="left" + bbox on native arrow path
        fig_box, ax_box = plt.subplots(figsize=(4.0, 3.0))
        ax_box.plot([0, 4], [0, 4])
        ax_box.format(xlim=(0, 4), ylim=(0, 4))
        ax_box.annotate(
            "Boxed Text",
            xy=(3.5, 1.0),
            xytext=(0.5, 2.5),
            bbox={"fc": "#fff8e1", "ec": "#444444", "pad": 4.0},
            arrowprops={"arrowstyle": "->", "color": "#0055cc"},
        )
        fig_box_bare, ax_box_bare = plt.subplots(figsize=(4.0, 3.0))
        ax_box_bare.plot([0, 4], [0, 4])
        ax_box_bare.format(xlim=(0, 4), ylim=(0, 4))
        ax_box_bare.annotate(
            "",
            xy=(3.5, 1.0),
            xytext=(0.5, 2.5),
            arrowprops={"arrowstyle": "->", "color": "#0055cc"},
        )
        line_re = re.compile(
            r'<line[^>]*x1="([^"]+)"[^>]*y1="([^"]+)"[^>]*x2="([^"]+)"[^>]*y2="([^"]+)"[^>]*stroke="#0055cc"'
        )
        mb_txt = line_re.search(fig_box.to_svg())
        mb_bare = line_re.search(fig_box_bare.to_svg())
        assert mb_txt is not None and mb_bare is not None
        # With default ha="left", text extends rightward from xytext, so clipped x1 must shift right!
        assert float(mb_txt.group(1)) > float(mb_bare.group(1)) + 8.0

        # 2) Custom alpha=0.7 (native arrow path with RGBA alpha, live render-time clipping)
        fig_alpha, ax_alpha = plt.subplots(figsize=(4.0, 3.0))
        ax_alpha.plot([0, 4], [0, 4])
        ax_alpha.format(xlim=(0, 4), ylim=(0, 4))
        ax_alpha.annotate(
            "Alpha Label",
            xy=(1.0, 1.0),
            xytext=(2.5, 2.5),
            ha="center",
            va="center",
            arrowprops={"arrowstyle": "->", "color": "#118822", "alpha": 0.7},
        )
        svg_alpha = fig_alpha.to_svg()
        alpha_re = re.compile(
            r'<line[^>]*x1="([^"]+)"[^>]*y1="([^"]+)"[^>]*x2="([^"]+)"[^>]*y2="([^"]+)"[^>]*stroke="#118822"[^>]*stroke-opacity="([^"]+)"'
        )
        m_alpha = alpha_re.search(svg_alpha)
        assert m_alpha is not None
        assert float(m_alpha.group(5)) == pytest.approx(0.7, abs=0.02)

        fig_alpha_bare, ax_alpha_bare = plt.subplots(figsize=(4.0, 3.0))
        ax_alpha_bare.plot([0, 4], [0, 4])
        ax_alpha_bare.format(xlim=(0, 4), ylim=(0, 4))
        ax_alpha_bare.annotate(
            "",
            xy=(1.0, 1.0),
            xytext=(2.5, 2.5),
            arrowprops={"arrowstyle": "->", "color": "#118822", "alpha": 0.7},
        )
        m_alpha_bare = alpha_re.search(fig_alpha_bare.to_svg())
        assert m_alpha_bare is not None
        len_alpha = float(
            np.hypot(
                float(m_alpha.group(3)) - float(m_alpha.group(1)),
                float(m_alpha.group(4)) - float(m_alpha.group(2)),
            )
        )
        len_alpha_bare = float(
            np.hypot(
                float(m_alpha_bare.group(3)) - float(m_alpha_bare.group(1)),
                float(m_alpha_bare.group(4)) - float(m_alpha_bare.group(2)),
            )
        )
        assert len_alpha < len_alpha_bare - 3.0

        # 3) Curved connectionstyle="arc3,rad=0.2"
        fig_curv, ax_curv = plt.subplots(figsize=(4.0, 3.0))
        ax_curv.plot([0, 4], [0, 4])
        ax_curv.format(xlim=(0, 4), ylim=(0, 4))
        ax_curv.annotate(
            "Curved Label",
            xy=(1.0, 1.0),
            xytext=(2.5, 2.5),
            ha="center",
            va="center",
            arrowprops={
                "arrowstyle": "->",
                "connectionstyle": "arc3,rad=0.2",
                "color": "#9900aa",
            },
        )
        spec_curv = json.loads(fig_curv.to_json())
        curv_lines = [
            s["Line"] for s in spec_curv["axes"][0]["series"][1:] if "Line" in s
        ]
        assert len(curv_lines) == 1
        cx0, cy0 = curv_lines[0]["x"][0], curv_lines[0]["y"][0]
        assert np.hypot(cx0 - 2.5, cy0 - 2.5) > 0.15

    def test_annotate_wide_w_bbox_alpha_arrow_starts_outside_rect_and_after_resize(
        self,
    ) -> None:
        rect_re = re.compile(
            r'<rect[^>]*\bx="([^"]+)"[^>]*\by="([^"]+)"[^>]*\bwidth="([^"]+)"[^>]*\bheight="([^"]+)"[^>]*fill="#ffffff"[^>]*stroke="#000000"'
        )
        line_re = re.compile(
            r'<line[^>]*\bx1="([^"]+)"[^>]*\by1="([^"]+)"[^>]*\bx2="([^"]+)"[^>]*\by2="([^"]+)"[^>]*stroke="#cc1111"'
        )

        fig, ax = plt.subplots(figsize=(5.0, 3.0))
        ax.plot([0.0, 1.0], [0.0, 1.0])
        ax.format(xlim=(0.0, 1.0), ylim=(0.0, 1.0))
        ax.annotate(
            "W" * 10,
            xy=(0.8, 0.5),
            xytext=(0.3, 0.5),
            ha="center",
            va="center",
            fontsize=15,
            bbox={"fc": "white", "ec": "black", "pad": 10},
            arrowprops={"arrowstyle": "->", "color": "#cc1111", "alpha": 0.9},
        )

        for size in (None, (7.0, 4.0)):
            if size is not None:
                fig.set_size_inches(*size)
            svg = fig.to_svg()
            mr = rect_re.search(svg)
            ml = line_re.search(svg)
            assert mr is not None, "Expected annotation bbox <rect> in SVG"
            assert ml is not None, "Expected arrow shaft <line> in SVG"
            bbox_right = float(mr.group(1)) + float(mr.group(3))
            arrow_start_x = float(ml.group(1))
            assert arrow_start_x > bbox_right, (
                f"Arrow start x={arrow_start_x:.2f} entered bbox right={bbox_right:.2f} (size={size})"
            )

        # Also verify curved path clips wide 'W' string outside the rendered bbox <rect>
        fig_c, ax_c = plt.subplots(figsize=(5.0, 3.0))
        ax_c.plot([0.0, 1.0], [0.0, 1.0])
        ax_c.format(xlim=(0.0, 1.0), ylim=(0.0, 1.0))
        ax_c.annotate(
            "W" * 10,
            xy=(0.85, 0.5),
            xytext=(0.3, 0.5),
            ha="center",
            va="center",
            fontsize=15,
            bbox={"fc": "white", "ec": "black", "pad": 10},
            arrowprops={
                "arrowstyle": "->",
                "connectionstyle": "arc3,rad=0.12",
                "color": "#cc1111",
            },
        )
        svg_c = fig_c.to_svg()
        mr_c = rect_re.search(svg_c)
        assert mr_c is not None
        bbox_right_c = float(mr_c.group(1)) + float(mr_c.group(3))
        poly_re = re.compile(r'<polyline[^>]*points="([^"]+)"[^>]*stroke="#cc1111"')
        path_re = re.compile(
            r'<path[^>]*\bd="M\s*([0-9.eE+-]+)[,\s]+([0-9.eE+-]+)[^"]*"[^>]*stroke="#cc1111"'
        )
        mp = poly_re.search(svg_c)
        md = path_re.search(svg_c)
        if mp is not None:
            first_x = float(mp.group(1).strip().split()[0].split(",")[0])
            assert first_x > bbox_right_c
        elif md is not None:
            first_x = float(md.group(1))
            assert first_x > bbox_right_c
        else:
            pytest.fail("Expected curved arrow shaft <polyline> or <path> in SVG")

    @pytest.mark.parametrize(
        "arrowprops",
        [
            {
                "arrowstyle": "->",
                "connectionstyle": "arc3,rad=0.12",
                "color": "#cc1111",
            },
            {
                "arrowstyle": "-|>",
                "color": "#cc1111",
            },
        ],
    )
    def test_custom_arrow_recomputes_on_shrink_resize_outside_bbox(
        self, arrowprops: dict
    ) -> None:
        rect_re = re.compile(
            r'<rect[^>]*\bx="([^"]+)"[^>]*\by="([^"]+)"[^>]*\bwidth="([^"]+)"[^>]*\bheight="([^"]+)"[^>]*stroke="#000000"'
        )
        poly_re = re.compile(r'<polyline[^>]*points="([^"]+)"[^>]*stroke="#cc1111"')
        path_re = re.compile(
            r'<path[^>]*\bd="M\s*([0-9.eE+-]+)[,\s]+([0-9.eE+-]+)[^"]*"[^>]*stroke="#cc1111"'
        )
        line_re = re.compile(
            r'<line[^>]*\bx1="([^"]+)"[^>]*\by1="([^"]+)"[^>]*stroke="#cc1111"'
        )

        fig, ax = plt.subplots(figsize=(5.0, 3.0))
        ax.format(xlim=(0.0, 1.0), ylim=(0.0, 1.0), spines="none", xticks=[], yticks=[])
        ax.annotate(
            "W" * 10,
            xy=(0.8, 0.5),
            xytext=(0.3, 0.5),
            ha="center",
            va="center",
            fontsize=15,
            bbox={"fc": "none", "ec": "black", "pad": 10},
            arrowprops=arrowprops,
        )
        # Shrink from 5x3 down to 4x3 AFTER annotate()
        fig.set_size_inches(4.0, 3.0)
        svg = fig.to_svg()

        mr = rect_re.search(svg)
        assert mr is not None, "Expected transparent annotation bbox <rect> in SVG"
        bbox_right = float(mr.group(1)) + float(mr.group(3))

        mp = poly_re.search(svg)
        md = path_re.search(svg)
        ml = line_re.search(svg)
        if mp is not None:
            start_x = float(mp.group(1).strip().split()[0].split(",")[0])
        elif md is not None:
            start_x = float(md.group(1))
        elif ml is not None:
            start_x = float(ml.group(1))
        else:
            pytest.fail(f"Expected custom arrow shaft in SVG for {arrowprops!r}")

        assert start_x > bbox_right, (
            f"Custom arrow start x={start_x:.2f} <= bbox right={bbox_right:.2f} "
            f"for {arrowprops!r} after shrinking 5x3 -> 4x3"
        )


class TestEmptyTickLabelsAndProxy:
    """`set_yticklabels([])` / `set_xticklabels([])` hide labels and `_TickLabelProxy` setters work."""

    def test_empty_tick_labels_hide_labels_in_svg_and_layout(self) -> None:
        fig, ax = plt.subplots()
        ax.plot([0, 10], [0, 10])
        ax.format(xlim=(0, 10), ylim=(0, 10), xticks=[0, 5, 10], yticks=[0, 5, 10])
        ax.set_xticklabels([])
        ax.set_yticklabels([])

        assert ax.get_xticklabels() == []
        assert ax.get_yticklabels() == []

        lay = json.loads(fig.layout_json())["axes"][0]
        assert all(t["label"] == "" for t in lay["x_ticks"]["major"])
        assert all(t["label"] == "" for t in lay["y_ticks"]["major"])

        svg = fig.to_svg()
        assert ">0<" not in svg
        assert ">5<" not in svg
        assert ">10<" not in svg

    def test_tick_label_kwargs_and_proxy_methods(self) -> None:
        fig, ax = plt.subplots()
        ax.plot([0, 1, 2], [0, 1, 2])
        ax.set_xticks([0, 1, 2])
        proxies = ax.set_xticklabels(
            ["A", "B", "C"],
            fontsize=11,
            color="#aa2200",
            rotation=30,
            fontweight="bold",
        )
        assert [p.get_text() for p in proxies] == ["A", "B", "C"]
        cfg = json.loads(fig.to_json())["axes"][0]["config"]
        assert cfg["tick_label_size_x"] == pytest.approx(11.0)
        assert cfg["tick_rotation_x"] == pytest.approx(30.0)

        tick_proxies = ax.get_xticklabels()
        assert len(tick_proxies) == 3
        tp = tick_proxies[0]
        tp.set_fontweight("bold")
        tp.set_color("#123456")
        tp.set_fontsize(12)
        tp.set_ha("right")
        assert tp.get_fontweight() == "bold"
        assert tp.get_color() == "#123456"
        assert tp.get_fontsize() == 12
        assert tp.get_horizontalalignment() == "right"

        # Verify _TickLabelProxy mutations propagate to axes config and rendered SVG
        cfg_after = json.loads(fig.to_json())["axes"][0]["config"]
        assert cfg_after["tick_label_size_x"] == pytest.approx(12.0)
        assert cfg_after["tick_label_color_x"] is not None
        svg_bold = fig.to_svg()
        assert 'font-weight="bold"' in svg_bold

    def test_tick_label_proxy_set_fontweight_bold_renders_in_svg(self) -> None:
        fig, ax = plt.subplots()
        ax.plot([0, 1, 2], [0, 1, 2])
        ax.set_xticks([0, 1, 2])
        ax.set_xticklabels(["T0", "T1", "T2"])
        ax.get_xticklabels()[0].set_fontweight("bold")

        svg = fig.to_svg()
        assert (
            re.search(r'<text[^>]*font-weight="bold"[^>]*>T0</text>', svg) is not None
        )


class TestLinesCollectionsAndFillBetweenLegend:
    """`ax.lines`, `ax.collections`, and `fill_between(label=...)` legend registration."""

    def test_lines_collections_and_fill_between_legend_handles(self) -> None:
        fig, ax = plt.subplots()
        x = np.linspace(0.0, 2.0, 8)
        ax.plot(x, x, label="curve")
        ax.axhline(0.5, label="ref_h")
        ax.axvline(1.0, label="ref_v")
        ax.step(x, x * 0.5, label="steps")
        assert len(ax.lines) == 4

        ax.fill_between(x, x - 0.2, x + 0.2, alpha=0.25, label="band")
        z = np.arange(16, dtype=np.float64).reshape(4, 4)
        ax.pcolormesh(z)
        ax.contour(z, levels=4)
        ax.contourf(z, levels=4)
        ax.scatter([0.5, 1.5], [0.5, 1.5], label="pts")
        assert len(ax.collections) == 5

        handles, labels = ax.get_legend_handles_labels()
        assert "band" in labels
        assert "curve" in labels
        assert "ref_h" in labels
        assert "ref_v" in labels
        assert "steps" in labels
        assert "pts" in labels
        assert len(handles) == len(labels)

        ax.legend(loc="ul")
        svg = fig.to_svg()
        assert "band" in svg

    def test_axes_clear_clears_lines_collections_and_legend_handles(self) -> None:
        fig, ax = plt.subplots()
        x = np.linspace(0.0, 1.0, 6)
        ax.plot(x, x, label="line1")
        ax.fill_between(x, x * 0.5, x * 1.5, label="band1")
        assert len(ax.lines) == 1
        assert len(ax.collections) == 1
        assert ax.get_legend_handles_labels()[1] == ["line1", "band1"]

        ax.clear()
        assert ax.lines == []
        assert ax.collections == []
        assert ax.get_legend_handles_labels() == ([], [])
        assert "<svg" in fig.to_svg()

    def test_clear_resets_inverted_limits_and_empty_yticklabels(self) -> None:
        fig, ax = plt.subplots()
        ax.plot([0, 1], [10, 90])
        ax.set_ylim(100, 1)
        ax.set_yticklabels([])
        assert ax.yaxis_inverted() is True
        assert ax.get_yticklabels() == []

        ax.clear()
        ax.plot([0, 5], [0, 5])
        assert ax.yaxis_inverted() is False
        ylo, yhi = ax.get_ylim()
        assert ylo < yhi
        lay = json.loads(fig.layout_json())["axes"][0]
        y_labels = [t["label"] for t in lay["y_ticks"]["major"] if t["label"]]
        assert len(y_labels) >= 2
        svg = fig.to_svg()
        assert any(f">{lbl}<" in svg for lbl in y_labels)

    def test_cla_clears_title_xlabel_ylabel_getters(self) -> None:
        fig, ax = plt.subplots()
        ax.plot([0, 1], [0, 1])
        ax.set_title("T")
        ax.set_xlabel("X")
        ax.set_ylabel("Y")
        assert ax.get_title() == "T"
        assert ax.get_xlabel() == "X"
        assert ax.get_ylabel() == "Y"

        ax.cla()
        assert ax.get_title() == ""
        assert ax.get_xlabel() == ""
        assert ax.get_ylabel() == ""
        svg = fig.to_svg()
        assert ">T<" not in svg
        assert ">X<" not in svg
        assert ">Y<" not in svg


class TestColorbarIndexingSizingAndProxy:
    """1-based `col=/cols=/row=/rows=`, `labelsize`/`ticklabelsize`, and mutable `_ColorbarProxy`."""

    def test_colorbar_one_based_row_col_indexing(self) -> None:
        fig, axs = plt.subplots(2, 2, share=False)
        z = np.arange(16, dtype=np.float64).reshape(4, 4)
        m = axs[0, 0].imshow(z, cmap="Viridis")
        axs[0, 1].imshow(z, cmap="Viridis")
        axs[1, 0].imshow(z, cmap="Fire")
        axs[1, 1].imshow(z, cmap="Fire")

        fig.colorbar(m, loc="b", col=1, label="Col1")
        fig.colorbar(m, loc="b", cols=(1, 2), label="Cols12")
        fig.colorbar(m, loc="r", row=2, label="Row2")
        fig.colorbar(m, loc="r", row=-1, label="LastRow")

        cbs = [
            g["Colorbar"]
            for g in json.loads(fig.to_json())["guides"]
            if "Colorbar" in g
        ]
        assert len(cbs) == 4
        assert cbs[0]["target"] == {
            "GridSpan": {"row_start": 0, "row_end": 1, "col_start": 0, "col_end": 0}
        }
        assert cbs[1]["target"] == {
            "GridSpan": {"row_start": 0, "row_end": 1, "col_start": 0, "col_end": 1}
        }
        assert cbs[2]["target"] == {
            "GridSpan": {"row_start": 1, "row_end": 1, "col_start": 0, "col_end": 1}
        }
        assert cbs[3]["target"] == {
            "GridSpan": {"row_start": 1, "row_end": 1, "col_start": 0, "col_end": 1}
        }

        with pytest.raises(IndexError):
            fig.colorbar(m, loc="b", col=0)
        with pytest.raises(IndexError):
            fig.colorbar(m, loc="r", row=0)
        with pytest.raises(IndexError):
            fig.colorbar(m, loc="b", col=3)

    def test_colorbar_labelsize_ticklabelsize_and_functional_proxy(self) -> None:
        fig, ax = plt.subplots()
        z = np.linspace(0.0, 1.0, 16).reshape(4, 4)
        m = ax.imshow(z, cmap="Viridis", vmin=0.0, vmax=1.0)

        cb = fig.colorbar(
            m,
            loc="r",
            label="Initial Label",
            labelsize=12,
            ticklabelsize="9pt",
        )
        cb0 = [
            g["Colorbar"]
            for g in json.loads(fig.to_json())["guides"]
            if "Colorbar" in g
        ][0]
        assert cb0["label_size"] == pytest.approx(12.0)
        assert cb0["tick_label_size"] == pytest.approx(9.0)

        # Mutate colorbar in place via returned proxy
        cb.set_label("Mutated Label", fontsize=14)
        cb.set_ticks([0.0, 0.5, 1.0])
        cb.set_ticklabels(["low", "mid", "high"])
        cb.minorticks_off()
        cb.ax.tick_params(labelsize=10)

        cb_after = [
            g["Colorbar"]
            for g in json.loads(fig.to_json())["guides"]
            if "Colorbar" in g
        ][0]
        assert cb_after["label"] == "Mutated Label"
        assert cb_after["label_size"] == pytest.approx(14.0)
        assert cb_after["tick_label_size"] == pytest.approx(10.0)
        assert cb_after["minor_ticks"] is False

        svg = fig.to_svg()
        assert "Mutated Label" in svg
        assert "Initial Label" not in svg
        assert "low" in svg and "mid" in svg and "high" in svg

    def test_axes_colorbar_proxy_and_sizing(self) -> None:
        fig, ax = plt.subplots()
        m = ax.imshow(np.arange(9, dtype=np.float64).reshape(3, 3), cmap="Plasma")
        cb = ax.colorbar(m, loc="r", label="Old", labelsize=11, ticklabelsize=8)
        cb.set_label("Axes CB New")
        svg = fig.to_svg()
        assert "Axes CB New" in svg
        assert "Old" not in svg

    def test_two_colorbars_clear_first_keeps_second_proxy_safe_and_valid(self) -> None:
        fig, axs = plt.subplots(1, 2, share=False)
        z = np.arange(9, dtype=np.float64).reshape(3, 3)
        m0 = axs[0].imshow(z, cmap="Viridis")
        m1 = axs[1].imshow(z, cmap="Fire")

        cb0 = axs[0].colorbar(m0, loc="r", label="CB0")
        cb1 = axs[1].colorbar(m1, loc="r", label="CB1")

        # Clear axs[0], removing colorbar 0
        axs[0].clear()

        # Mutating old proxy 0 must be a safe no-op and must NOT mutate colorbar 1!
        cb0.set_label("STALE_SHOULD_NOT_APPLY")
        # Mutating surviving proxy 1 must still work without IndexError!
        cb1.set_label("CB1_UPDATED")

        cbs = [
            g["Colorbar"]
            for g in json.loads(fig.to_json())["guides"]
            if "Colorbar" in g
        ]
        assert len(cbs) == 1
        assert cbs[0]["label"] == "CB1_UPDATED"
        svg = fig.to_svg()
        assert "CB1_UPDATED" in svg
        assert "STALE_SHOULD_NOT_APPLY" not in svg

    def test_colorbar_id_monotonic_across_clear_inset_rebuild(self) -> None:
        fig, axs = plt.subplots(1, 2, share=False)
        z = np.arange(9, dtype=np.float64).reshape(3, 3)
        m0 = axs[0].imshow(z, cmap="Viridis")
        m1 = axs[1].imshow(z, cmap="Fire")

        cb0 = axs[0].colorbar(m0, loc="r", label="CB0_OLD")
        axs[0].clear()
        axs[0].inset_axes((-0.2, 0.8, 0.5, 0.5), indicate_zoom=False)
        # Triggers _sync_spec_for_render -> _roundtrip_spec_doc -> _rebind_handle
        _ = fig.to_svg()

        cb1 = axs[1].colorbar(m1, loc="r", label="CB1_FRESH")
        cb0.set_label("STALE_COLLISION")

        cbs = [
            g["Colorbar"]
            for g in json.loads(fig.to_json())["guides"]
            if "Colorbar" in g
        ]
        assert len(cbs) == 1
        assert cbs[0]["label"] == "CB1_FRESH"
        cb1.set_label("CB1_OK")
        svg = fig.to_svg()
        assert "CB1_OK" in svg
        assert "STALE_COLLISION" not in svg

    def test_clear_purges_queued_2d_colorbar_before_flush(self) -> None:
        fig, axs = plt.subplots(1, 2, share=False)
        z = np.arange(9, dtype=np.float64).reshape(3, 3)
        m0 = axs[0].imshow(z, cmap="Viridis")
        axs[1].plot([0, 1], [0, 1])

        cb_q = axs[0].colorbar(m0, loc="r", label="QUEUED_GHOST", queue=True)
        axs[0].clear()
        cb_q.set_label("STALE_QUEUED")

        svg = fig.to_svg()
        cbs = [
            g["Colorbar"]
            for g in json.loads(fig.to_json())["guides"]
            if "Colorbar" in g
        ]
        assert len(cbs) == 0
        assert "QUEUED_GHOST" not in svg
        assert "STALE_QUEUED" not in svg

    def test_queued_and_implicit_1d_colorbar_proxies_work_after_to_svg(self) -> None:
        # 1) Explicit queue=True colorbar proxy
        fig1, ax1 = plt.subplots()
        m = ax1.imshow(np.arange(9, dtype=np.float64).reshape(3, 3), cmap="Viridis")
        cb_q = ax1.colorbar(m, loc="r", label="QueuedInit", queue=True)
        svg_before = fig1.to_svg()
        assert "QueuedInit" in svg_before

        cb_q.set_label("QueuedAfterSvg")
        svg_after = fig1.to_svg()
        assert "QueuedAfterSvg" in svg_after
        assert "QueuedInit" not in svg_after

        # 2) Implicit 1D artist colorbar proxy
        fig2, ax2 = plt.subplots()
        ax2.plot([0, 1], [0, 1], label="S1")
        ax2.plot([0, 1], [1, 0], label="S2")
        cb_1d = ax2.colorbar(loc="r", label="OneDInit")
        svg_1d_before = fig2.to_svg()
        assert "OneDInit" in svg_1d_before

        cb_1d.set_label("OneDAfterSvg")
        svg_1d_after = fig2.to_svg()
        assert "OneDAfterSvg" in svg_1d_after
        assert "OneDInit" not in svg_1d_after

    def test_colorbar_ax_set_yticks_mutates_colorbar_not_plot_axes(self) -> None:
        fig, ax = plt.subplots()
        ax.imshow(
            np.linspace(0.0, 1.0, 16).reshape(4, 4),
            cmap="Viridis",
            vmin=0.0,
            vmax=1.0,
        )
        ax.set_yticks([0.0, 3.0])
        cb = fig.colorbar(loc="r", label="Val")

        cb.ax.set_yticks([0.2, 0.8])
        spec = json.loads(fig.to_json())
        assert spec["axes"][0]["config"]["yticks"] == [0.0, 3.0]
        cbs = [g["Colorbar"] for g in spec["guides"] if "Colorbar" in g]
        assert cbs[0]["ticks"] == [0.2, 0.8]

    def test_figure_legend_preserves_zero_based_row_indexing(self) -> None:
        fig, axs = plt.subplots(2, 2, share=False)
        axs[0, 0].plot([0, 1], [0, 1], label="TopLine")
        axs[1, 0].plot([0, 1], [1, 0], label="BotLine")
        fig.legend(loc="r", row=0)
        legs = [
            g["Legend"] for g in json.loads(fig.to_json())["guides"] if "Legend" in g
        ]
        assert legs[0]["target"] == {
            "GridSpan": {"row_start": 0, "row_end": 0, "col_start": 0, "col_end": 1}
        }


class TestEmbedHtmlSharedRuntimeAndFacecolor:
    """`to_embed_html(include_js=False, facecolor=...)` + shared runtime helpers."""

    def test_embed_html_include_js_false_and_shared_runtime_helpers(self) -> None:
        fig, ax = plt.subplots()
        ax.plot([0, 1, 2], [0, 1, 4], label="Quadratic")
        ax.legend(loc="ul")

        html_full = fig.to_embed_html(include_js=True)
        html_slim = fig.to_embed_html(include_js=False)

        assert len(html_slim) < len(html_full) - 20_000
        assert "__plotatoInitEmbed(" in html_slim

        runtime_js = plt.embed_html_runtime_js()
        assert isinstance(runtime_js, str)
        assert len(runtime_js) > 10_000
        assert "__plotatoInitEmbed" in runtime_js

        script_tag = plt.embed_html_script_tag()
        assert script_tag.startswith("<script>")
        assert script_tag.endswith("</script>")
        assert runtime_js in script_tag

    def test_embed_html_facecolor_override_and_transparent(self) -> None:
        fig, ax = plt.subplots()
        ax.plot([0, 1], [0, 1])

        html_hex = fig.to_embed_html(facecolor="#f8f8f8")
        assert "#f8f8f8" in html_hex.lower()

        html_none = fig.to_embed_html(facecolor="none")
        assert "transparent" in html_none.lower()

    def test_embed_html_runtime_last_queue_bootstrap(self) -> None:
        fig1, ax1 = plt.subplots()
        ax1.plot([0, 1], [0, 1])
        fig2, ax2 = plt.subplots()
        ax2.plot([0, 1], [1, 0])

        frag1 = fig1.to_embed_html(include_js=False)
        frag2 = fig2.to_embed_html(include_js=False)
        runtime_tag = plt.embed_html_script_tag()

        # Runtime-last page assembly: fragments emitted BEFORE shared runtime script tag
        page = f"{frag1}\n{frag2}\n{runtime_tag}"
        assert page.index("__plotatoInitEmbed") < page.index(runtime_tag)
        # Queue bootstrap queues pending embed IDs until runtime script loads
        assert "window.__plotatoEmbedQueue" in frag1
        assert "window.__plotatoEmbedQueue" in frag2
        assert "window.__plotatoEmbedQueue" in runtime_tag


class TestCustomArrowRefreshPreservesMsMirrorAndTwins:
    """In-place `restore_from_json` arrow refresh preserves MS NaN series and sibling twins."""

    @pytest.mark.parametrize("with_suptitle_and_inset", [False, True])
    def test_custom_arrow_two_resizes_preserve_ms_mirror_and_sibling_twinx(
        self,
        with_suptitle_and_inset: bool,
    ) -> None:
        fig, axs = plt.subplots(1, 2, share=False, figsize=(10.0, 3.0))
        axs[0].ms_mirror(
            [100.0, 150.0, 200.0],
            [0.8, 0.3, 0.5],
            [100.0, 175.0, 250.0],
            [0.7, 0.9, 0.4],
        )
        before_spec = json.loads(fig.to_json())
        ms_series_before = before_spec["axes"][0]["series"]
        ms_count = len(ms_series_before)

        axs[0].annotate(
            "WWWWWWWWWW",
            xy=(230.0, 0.5),
            xytext=(120.0, 0.5),
            fontsize=15,
            ha="center",
            va="center",
            bbox={"fc": "none", "ec": "black", "pad": 10},
            arrowprops={
                "arrowstyle": "-|>",
                "connectionstyle": "arc3,rad=0.12",
                "color": "#aa0000",
            },
        )
        t = axs[1].twinx()
        if with_suptitle_and_inset:
            axs[1].format(suptitle="demo")
            axs[1].inset_axes((-0.2, 0.8, 0.5, 0.5), indicate_zoom=False)

        # Render at 10 -> 8 -> 10 inches to trigger repeated custom-arrow refreshes
        _ = fig.to_svg()
        fig.set_size_inches(8.0, 3.0)
        _ = fig.to_svg()
        fig.set_size_inches(10.0, 3.0)
        _ = fig.to_svg()

        # MS series count and arrays must be completely intact (not split or overwritten)
        after_spec = json.loads(fig.to_json())
        series_after = after_spec["axes"][0]["series"]
        assert len(series_after) == ms_count + 1
        assert series_after[:ms_count] == ms_series_before

        # Sibling twin must remain live and attached to the figure
        t.plot([0.0, 1.0], [9.0, 10.0], color="#009944")
        final_spec = json.loads(fig.to_json())
        twin_series = final_spec["axes"][1]["twin_x"]["series"]
        assert len(twin_series) == 1
        assert twin_series[0]["Line"]["y"] == [9.0, 10.0]
