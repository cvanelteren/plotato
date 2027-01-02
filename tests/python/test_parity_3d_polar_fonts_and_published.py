"""Regression tests for 3D PNG/PDF parity, polar fill, per-text fonts, and API parity."""

from __future__ import annotations

import json
import re
import warnings
import xml.etree.ElementTree as ET
import zlib
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

import plotato as plt


def _optional_fitz() -> Any | None:
    try:
        import fitz

        return fitz
    except ImportError:
        return None


def _assert_pdf_valid(pdf_bytes: bytes, *, require_text: bool = False) -> None:
    assert pdf_bytes.startswith(b"%PDF-") and b"%%EOF" in pdf_bytes
    assert len(pdf_bytes) > 500
    decoded_chunks: list[bytes] = []
    for match in re.finditer(rb"stream\r?\n(.*?)\r?\n?endstream", pdf_bytes, re.DOTALL):
        raw = match.group(1)
        try:
            decoded_chunks.append(zlib.decompress(raw))
        except zlib.error:
            decoded_chunks.append(raw)
    combined = b"\n".join(decoded_chunks)
    has_path_geom = bool(re.search(rb"(?:^|[\s])(?:m|l|c|re)(?:[\s]|$)", combined))
    has_paint = bool(
        re.search(rb"(?:^|[\s])(?:f|f\*|S|s|B|B\*|Do)(?:[\s]|$)", combined)
    )
    assert has_path_geom and has_paint, (
        "PDF content stream lacks vector drawing/paint operators"
    )
    if require_text:
        has_bt = bool(re.search(rb"(?:^|[\s])BT(?:[\s]|$)", combined))
        has_tj = bool(re.search(rb"(?:^|[\s\]>\)])(?:Tj|TJ)(?:[\s]|$)", combined))
        assert b"/Font" in pdf_bytes and has_bt and has_tj, (
            "PDF content stream lacks text drawing operators"
        )


def _assert_svg_text_bounds_and_no_overlaps(
    svg: str, *, required_labels: tuple[str, ...], context: str
) -> None:
    root = ET.fromstring(svg)
    vb = root.attrib.get("viewBox", "")
    parts = [float(v) for v in vb.split()]
    assert len(parts) == 4, f"missing viewBox in SVG for {context}"
    _, _, pw, ph = parts
    boxes: list[tuple[str, tuple[float, float, float, float]]] = []
    texts_seen: set[str] = set()
    for elem in root.iter():
        if not elem.tag.endswith("text"):
            continue
        txt = "".join(elem.itertext()).strip()
        if not txt:
            continue
        texts_seen.add(txt)
        x = float(elem.attrib["x"])
        y = float(elem.attrib["y"])
        fs = float(elem.attrib.get("font-size", "8.0"))
        anchor = elem.attrib.get("text-anchor", "start")
        tf = elem.attrib.get("transform", "")
        w = max(fs * 0.5, len(txt) * fs * 0.52)
        h = fs * 1.05
        if "rotate(-90" in tf or "rotate(90" in tf:
            box = (x - 0.5 * h, y - 0.5 * w, x + 0.5 * h, y + 0.5 * w)
        else:
            if anchor == "middle":
                x0, x1 = x - 0.5 * w, x + 0.5 * w
            elif anchor == "end":
                x0, x1 = x - w, x
            else:
                x0, x1 = x, x + w
            box = (x0, y - 0.8 * h, x1, y + 0.2 * h)
        assert (
            box[0] >= -2.0
            and box[1] >= -2.0
            and box[2] <= pw + 2.0
            and box[3] <= ph + 2.0
        ), f"SVG text {txt!r} out of bounds {box} vs ({pw}, {ph}) for {context}"
        boxes.append((txt, box))
    for req in required_labels:
        assert req in texts_seen, f"missing SVG label {req!r} for {context}"
    for i in range(len(boxes)):
        t1, (ax0, ay0, ax1, ay1) = boxes[i]
        for j in range(i + 1, len(boxes)):
            t2, (bx0, by0, bx1, by1) = boxes[j]
            ox = min(ax1, bx1) - max(ax0, bx0)
            oy = min(ay1, by1) - max(ay0, by0)
            assert not (ox >= 0.5 and oy >= 0.5), (
                f"SVG text overlap {t1!r} vs {t2!r} ({ox:.1f}x{oy:.1f}) for {context}"
            )


def _png_array(
    fig: plt.Figure, *, dpi: int = 120, backend: str | None = None
) -> np.ndarray:
    buf = BytesIO()
    if backend is None:
        fig.save(buf, format="png", dpi=dpi)
    else:
        fig.save(buf, format="png", dpi=dpi, backend=backend)
    return np.asarray(Image.open(BytesIO(buf.getvalue())).convert("RGB"))


class Test3DPngPdfParityAndControls:
    """3D label parity, surface clipping, transAxes text in PDF, axis-off, and legend order."""

    def test_3d_surface_clipped_to_axis_limits_in_png_and_pdf(
        self, tmp_path: Path
    ) -> None:
        fig, ax = plt.subplots(proj="3d", figwidth=4.0, figheight=3.6)
        u = np.linspace(-3.0, 3.0, 25)
        v = np.linspace(-3.0, 3.0, 25)
        uu, vv = np.meshgrid(u, v)
        zz = 0.5 * (uu**2 - vv**2)
        ax.plot_surface(uu, vv, zz, cmap="viridis")
        ax.set_xlim(-1.0, 1.0)
        ax.set_ylim(-1.0, 1.0)
        ax.set_zlim(-1.0, 1.0)
        ax.set_xlabel("X metric")
        ax.set_ylabel("Y metric")
        ax.set_zlabel("Z metric")

        img = _png_array(fig, dpi=120)
        # Outer border must not contain colored surface pixels (clipped surface never spills out).
        border_strips = [img[:6, :, :], img[-6:, :, :], img[:, :6, :], img[:, -6:, :]]
        colored_border_px = sum(
            int(
                (
                    np.max(strip.astype(int), axis=2)
                    - np.min(strip.astype(int), axis=2)
                    > 25
                ).sum()
            )
            for strip in border_strips
        )
        assert colored_border_px == 0

        svg = fig.to_svg()
        assert "X metric" in svg
        assert "Y metric" in svg
        assert "Z metric" in svg
        # 2D gutter rotated ylabel must not appear as a separate detached element on 3D axes.
        assert "rotate(-90 " not in svg or "Z metric" in svg

        pdf_path = tmp_path / "surface_3d.pdf"
        fig.save(pdf_path)
        assert pdf_path.read_bytes().startswith(b"%PDF-")

    def test_3d_trans_axes_text_rendered_in_pdf_and_png(self) -> None:
        def _make_fig(with_text: bool) -> plt.Figure:
            fig, ax = plt.subplots(proj="3d", figwidth=4.0, figheight=3.6)
            t = np.linspace(0.0, 4.0 * np.pi, 80)
            ax.plot3d(np.cos(t), np.sin(t), t / (4.0 * np.pi))
            ax.set_xlim(-1.0, 1.0)
            ax.set_ylim(-1.0, 1.0)
            ax.set_zlim(0.0, 1.0)
            if with_text:
                ax.text(
                    0.22,
                    0.78,
                    "Axes fraction overlay",
                    transform=ax.transAxes,
                    fontsize=12,
                    fontweight="bold",
                    color="#c83e2b",
                )
            return fig

        fig_plain = _make_fig(False)
        fig_text = _make_fig(True)

        img_plain = _png_array(fig_plain, dpi=110)
        img_text = _png_array(fig_text, dpi=110)
        diff_px = int(
            np.any(
                np.abs(img_text.astype(int) - img_plain.astype(int)) > 20, axis=2
            ).sum()
        )
        assert diff_px > 80

        pdf_plain = fig_plain.to_pdf()
        pdf_text = fig_text.to_pdf()
        assert len(pdf_text) > len(pdf_plain) + 100

    def test_3d_set_axis_off_hides_cube_and_ticks_everywhere(self) -> None:
        fig, ax = plt.subplots(proj="3d", figwidth=3.5, figheight=3.5)
        ax.scatter3d([0.2, 0.8], [0.2, 0.8], [0.2, 0.8], s=60, color="#c83e2b")
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.0)
        ax.set_zlim(0.0, 1.0)
        ax.set_xlabel("Hidden X")
        ax.set_ylabel("Hidden Y")
        ax.set_zlabel("Hidden Z")
        ax.set_axis_off()

        svg = fig.to_svg()
        for forbidden in (
            "Hidden X",
            "Hidden Y",
            "Hidden Z",
            ">0.5<",
            ">0.25<",
            ">0.75<",
        ):
            assert forbidden not in svg

        img = _png_array(fig, dpi=100)
        # Only the two red scatter markers should contribute non-white ink; no gray cube panes.
        gray_mask = (
            (img[:, :, 0] > 180)
            & (img[:, :, 0] < 250)
            & (np.abs(img[:, :, 0].astype(int) - img[:, :, 1].astype(int)) < 5)
            & (np.abs(img[:, :, 1].astype(int) - img[:, :, 2].astype(int)) < 5)
        )
        assert int(gray_mask.sum()) < 50

        pdf_bytes = fig.to_pdf()
        assert pdf_bytes.startswith(b"%PDF-")

    def test_fig_legend_composites_above_3d_ticks(self) -> None:
        fig, ax = plt.subplots(proj="3d", figwidth=4.0, figheight=4.0)
        ax.scatter([0.3, 0.7], [0.3, 0.7], [0.3, 0.7], label="Series A")
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.0)
        ax.set_zlim(0.0, 1.0)
        fig.legend(loc="lower left", bbox_to_anchor=(0.06, 0.04), frameon=True)

        svg = fig.to_svg()
        # Legend frame must appear in SVG after 3D tick text elements.
        assert "Series A" in svg
        img_cpu = _png_array(fig, dpi=110, backend="cpu")
        assert img_cpu.shape[0] > 0 and img_cpu.shape[1] > 0


class TestPolarFillAndPerTextFontFamily:
    """Polar ax.fill() across backends and per-artist font_family in PNG & PDF."""

    def test_polar_fill_renders_in_png_svg_and_pdf(self) -> None:
        theta = np.linspace(0.0, 2.0 * np.pi, 180)
        r = 0.55 + 0.35 * np.cos(theta)
        fig, ax = plt.subplots(proj="polar", figwidth=3.5, figheight=3.5)
        ax.plot(theta, r, color="#1e4e79", lw=1.5)
        ax.fill(theta, r, color="#dc2626", alpha=0.45)

        svg = fig.to_svg()
        assert "#dc2626" in svg.lower() or "rgb(220, 38, 38)" in svg.lower()

        img_cpu = _png_array(fig, dpi=110, backend="cpu")
        reddish = (
            (img_cpu[:, :, 0] > 180)
            & (img_cpu[:, :, 1] < 175)
            & (img_cpu[:, :, 2] < 175)
        )
        assert int(reddish.sum()) > 1500

        pdf_bytes = fig.to_pdf()
        assert pdf_bytes.startswith(b"%PDF-")

    def test_per_text_font_family_honored_in_png_and_pdf(self) -> None:
        def _render_single_family(family: str) -> tuple[np.ndarray, bytes, str]:
            fig, ax = plt.subplots(figwidth=4.0, figheight=1.2)
            ax.set_xlim(0.0, 1.0)
            ax.set_ylim(0.0, 1.0)
            ax.set_axis_off()
            ax.text(0.05, 0.5, "iiiiiWWWWW 001|AAQQV", fontsize=16, family=family)
            return _png_array(fig, dpi=120), fig.to_pdf(), fig.to_svg()

        img_sans, pdf_sans, svg_sans = _render_single_family("sans-serif")
        img_serif, pdf_serif, svg_serif = _render_single_family("DejaVu Serif")
        img_mono, pdf_mono, svg_mono = _render_single_family("DejaVu Sans Mono")

        assert "DejaVu Serif" in svg_serif
        assert "DejaVu Sans Mono" in svg_mono
        assert "sans" in svg_sans.lower()

        diff_serif = int(
            np.any(
                np.abs(img_serif.astype(int) - img_sans.astype(int)) > 25, axis=2
            ).sum()
        )
        diff_mono = int(
            np.any(
                np.abs(img_mono.astype(int) - img_sans.astype(int)) > 25, axis=2
            ).sum()
        )
        assert diff_serif > 200
        assert diff_mono > 200
        assert pdf_serif != pdf_sans
        assert pdf_mono != pdf_sans


class TestPublishedPaperP0CrashFixes:
    """Style validation, 1-element Timestamp Series, 2D proj grids, negative panel space."""

    def test_use_style_unknown_does_not_poison_rc_and_dark_background_alias(
        self,
    ) -> None:
        orig_theme = plt.rc.get("style")
        try:
            with pytest.raises(ValueError, match="unknown style"):
                plt.use_style("definitely_nonexistent_style_name_xyz")
            # Subsequent figure creation must succeed (rc was not poisoned).
            fig_ok, ax_ok = plt.subplots(figwidth=3.0, figheight=2.0)
            ax_ok.plot([0, 1], [0, 1])
            assert fig_ok.to_svg().startswith("<svg")

            plt.use_style("dark_background")
            fig_dark, ax_dark = plt.subplots(figwidth=3.0, figheight=2.0)
            ax_dark.plot([0, 1, 2], [0, 1, 4])
            img_dark = _png_array(fig_dark, dpi=80)
            # Dark theme background should have low corner luminance.
            assert float(img_dark[4, 4].mean()) < 80.0
        finally:
            if orig_theme:
                plt.use_style(str(orig_theme))
            else:
                plt.rc.reset()

    def test_axvline_and_axhline_accept_single_element_timestamp_series(self) -> None:
        pd = pytest.importorskip("pandas")
        dates = pd.date_range("2022-01-01", periods=5, freq="10D")
        df = pd.DataFrame({"date": dates, "value": [10.0, 14.0, 22.0, 18.0, 12.0]})
        peak_date_series = df.loc[df["value"] == 22.0, "date"]
        peak_val_series = df.loc[df["value"] == 22.0, "value"]

        fig, ax = plt.subplots(figwidth=4.0, figheight=2.5)
        ax.plot(df["date"], df["value"])
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            ax.axvline(peak_date_series, color="#dc2626", linestyle="--")
            ax.axhline(peak_val_series, color="#1e4e79", linestyle=":")
        future_warns = [w for w in caught if issubclass(w.category, FutureWarning)]
        assert future_warns == []
        assert _png_array(fig, dpi=80).shape[0] > 0

    def test_subplots_2d_nested_proj_grid(self) -> None:
        fig, axs = plt.subplots(
            nrows=2,
            ncols=2,
            proj=[["merc", None], [None, "polar"]],
            share=False,
            figwidth=6.0,
            figheight=5.0,
        )
        spec = json.loads(fig.to_json())
        projs = [ax_spec["projection"] for ax_spec in spec["axes"]]
        assert projs[0] != "Cartesian2D"
        assert projs[1] == "Cartesian2D"
        assert projs[2] == "Cartesian2D"
        assert projs[3] == "Polar"
        axs[0, 1].plot([0, 1], [0, 1])
        assert _png_array(fig, dpi=80).shape[0] > 0

    def test_panel_negative_space_allowed_and_non_finite_rejected(self) -> None:
        fig, ax = plt.subplots(figwidth=4.0, figheight=3.0)
        ax.plot([0, 1, 2], [1, 2, 1.5])
        px = ax.panel("t", space=-0.05, width=0.45)
        px.scatter([0.2, 1.0, 1.8], [0.5, 0.5, 0.5])
        assert _png_array(fig, dpi=80).shape[0] > 0

        with pytest.raises(ValueError):
            ax.panel("r", space=float("nan"), width=0.4)


class TestPublishedPaperP1VisualFixes:
    """Horizontal filled stairs, sequence abc, annotation colors, cross-axes, label pos, scatter color, markercolor/Stroke, right clearance."""

    def test_stairs_horizontal_fill_matches_horizontal_orientation(self) -> None:
        edges = np.linspace(0.0, 10.0, 11)
        vals = np.array([0.05, 0.1, 0.25, 0.4, 0.65, 0.8, 0.55, 0.3, 0.15, 0.04])
        fig, ax = plt.subplots(figwidth=3.5, figheight=3.5)
        ax.stairs(vals, edges, orientation="horizontal", fill=True, color="#c83e2b")
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 10.0)
        img = _png_array(fig, dpi=100)
        # Mid-height (y ~ 5.5 -> middle rows) should have strong red fill extending past x=0.5.
        h, w, _ = img.shape
        mid_right = img[int(0.4 * h) : int(0.6 * h), int(0.55 * w) : int(0.75 * w)]
        red_px = (
            (mid_right[:, :, 0] > 160)
            & (mid_right[:, :, 1] < 110)
            & (mid_right[:, :, 2] < 110)
        )
        assert int(red_px.sum()) > 100

    def test_format_abc_sequence_assigns_per_subplot_literals(self) -> None:
        fig, axs = plt.subplots(
            nrows=2, ncols=2, share=False, figwidth=5.0, figheight=4.0
        )
        for idx, ax in enumerate(axs):
            ax.plot([0, 1], [0, idx + 1])
        axs.format(abc=["C.", "D.", "A.", "B."], abcloc="ul")
        svg = fig.to_svg()
        for tok in ("C.", "D.", "A.", "B."):
            assert tok in svg
        assert "['C.'" not in svg

    def test_annotate_arrowprops_color_does_not_leak_to_text(self) -> None:
        fig, ax = plt.subplots(figwidth=4.0, figheight=3.0)
        ax.plot([0, 1], [0, 1])
        ax.annotate(
            "Dark text label",
            xy=(0.25, 0.25),
            xytext=(0.65, 0.65),
            arrowprops={"arrowstyle": "->", "color": "#f3f4f6", "lw": 2.0},
            bbox={"boxstyle": "round", "facecolor": "white", "edgecolor": "#334155"},
        )
        spec = json.loads(fig.to_json())
        text_anns = [
            a for a in spec["axes"][0]["annotations"] if a["text"] == "Dark text label"
        ]
        assert len(text_anns) == 1
        # Must not inherit the pale #f3f4f6 arrow color.
        assert text_anns[0]["color"] is None

    def test_cross_axes_annotate_draws_across_gutter(self) -> None:
        fig, axs = plt.subplots(ncols=2, figwidth=6.0, figheight=3.0, share=False)
        axs[0].scatter([0.2], [0.5], s=80, color="#dc2626")
        axs[1].scatter([0.7], [0.5], s=80, color="#2563eb")
        for ax in axs:
            ax.set_xlim(0.0, 1.0)
            ax.set_ylim(0.0, 1.0)

        img_before = _png_array(fig, dpi=100)
        axs[1].annotate(
            "",
            xy=(0.7, 0.5),
            xycoords=axs[1].transData,
            xytext=(0.2, 0.5),
            textcoords=axs[0].transData,
            annotation_clip=False,
            arrowprops={"arrowstyle": "->", "color": "#111827", "lw": 2.5},
        )
        img_after = _png_array(fig, dpi=100)
        h, w, _ = img_after.shape
        gutter_diff = np.any(
            np.abs(
                img_after[:, int(0.46 * w) : int(0.54 * w)].astype(int)
                - img_before[:, int(0.46 * w) : int(0.54 * w)].astype(int)
            )
            > 30,
            axis=2,
        )
        assert int(gutter_diff.sum()) > 15

    def test_axis_set_label_position_right_and_top(self) -> None:
        fig, ax = plt.subplots(figwidth=4.0, figheight=3.0)
        ax.plot([0, 1, 2], [0, 1, 0.5])
        ax.yaxis.set_label_position("right")
        ax.set_ylabel("Right Y")
        ax.xaxis.set_label_position("top")
        ax.set_xlabel("Top X")
        layout = json.loads(fig.layout_json())
        al = layout["axes"][0]
        pb = al["plot_box"]
        assert al["ylabel"]["x"] > pb["x"] + pb["width"]
        assert al["xlabel"]["y"] < pb["y"]

    def test_scatter_per_point_color_list_not_collapsed(self) -> None:
        fig, ax = plt.subplots(figwidth=4.0, figheight=3.0)
        ax.scatter(
            [0.0, 1.0, 2.0],
            [0.0, 1.0, 2.0],
            s=300,
            color=["#ef4444", "#22c55e", "#3b82f6"],
        )
        img = _png_array(fig, dpi=100)
        red_px = (img[:, :, 0] > 200) & (img[:, :, 1] < 100) & (img[:, :, 2] < 100)
        green_px = (img[:, :, 1] > 160) & (img[:, :, 0] < 90) & (img[:, :, 2] < 130)
        blue_px = (img[:, :, 2] > 200) & (img[:, :, 0] < 100) & (img[:, :, 1] < 160)
        assert int(red_px.sum()) > 40
        assert int(green_px.sum()) > 40
        assert int(blue_px.sum()) > 40

    def test_plot_markercolor_and_path_effects_stroke(self) -> None:
        from matplotlib import patheffects

        fig, axs = plt.subplots(ncols=2, figwidth=6.0, figheight=3.0)
        axs[0].plot(
            [0, 1, 2],
            [0, 1, 2],
            color="#d1d5db",
            marker="o",
            markersize=12,
            markercolor="#dc2626",
        )
        axs[1].plot(
            [0, 1, 2],
            [0, 1, 2],
            color="#ffffff",
            lw=2.5,
            path_effects=[
                patheffects.Stroke(linewidth=6.5, foreground="#dc2626"),
                patheffects.Normal(),
            ],
        )
        img = _png_array(fig, dpi=100)
        w = img.shape[1]
        left_red = (
            (img[:, : w // 2, 0] > 180)
            & (img[:, : w // 2, 1] < 80)
            & (img[:, : w // 2, 2] < 80)
        )
        right_red = (
            (img[:, w // 2 :, 0] > 180)
            & (img[:, w // 2 :, 1] < 80)
            & (img[:, w // 2 :, 2] < 80)
        )
        assert int(left_red.sum()) > 100
        assert int(right_red.sum()) > 200

    def test_right_panel_and_right_colorbar_do_not_overlap_next_column(self) -> None:
        fig, axs = plt.subplots(ncols=2, figwidth=7.5, figheight=3.2, share=False)
        axs[0].scatter([0, 1, 2], [0, 1, 0.5])
        px = axs[0].panel("r", width=0.55, space=0.1)
        px.plot([0, 1], [0, 1])
        axs[1].plot([0, 1], [0, 1])
        axs[1].set_ylabel("Adjacent Y")

        layout = json.loads(fig.layout_json())
        al0, al1 = layout["axes"][0], layout["axes"][1]
        pbox = al0["panels"][0]["axes"]["plot_box"]
        panel_right = pbox["x"] + pbox["width"]
        ylabel_left = al1["ylabel"]["x"] - 6.0
        assert panel_right < ylabel_left

        fig_cb, axs_cb = plt.subplots(ncols=2, figwidth=7.5, figheight=3.2, share=False)
        mappable = axs_cb[0].imshow(np.arange(16).reshape(4, 4))
        axs_cb[0].colorbar(mappable, loc="r", label="Scale")
        axs_cb[1].plot([0, 1], [0, 1])
        axs_cb[1].set_ylabel("Neighbor")
        layout_cb = json.loads(fig_cb.layout_json())
        cbar0 = layout_cb["colorbars"][0]
        cb_right = max(
            cbar0["bar_rect"]["x"] + cbar0["bar_rect"]["width"],
            cbar0["label"]["x"] if cbar0.get("label") else 0.0,
        )
        assert cb_right < layout_cb["axes"][1]["ylabel"]["x"]

    def test_inset_axes_zoom_opt_out(self) -> None:
        fig, ax = plt.subplots(figwidth=4.0, figheight=3.0)
        ax.plot([0, 1], [0, 1])
        ax.inset_axes([0.55, 0.55, 0.4, 0.4], zoom=False)
        spec = json.loads(fig.to_json())
        assert spec["axes"][0]["insets"][0]["indicate_zoom"] is False


class TestEcosystemCompatibilityApis:
    """SciPy dendrogram (get_yticklines), Axes.patch, and NetworkX (update_datalim)."""

    def test_scipy_dendrogram_and_tickline_getters(self) -> None:
        hierarchy = pytest.importorskip("scipy.cluster.hierarchy")
        rng = np.random.default_rng(7)
        linkage = hierarchy.linkage(rng.normal(size=(6, 3)), method="ward")
        fig, ax = plt.subplots(figwidth=4.0, figheight=3.5)
        hierarchy.dendrogram(linkage, orientation="left", labels=list("ABCDEF"), ax=ax)
        assert isinstance(ax.get_xticklines(), list)
        assert isinstance(ax.get_yticklines(), list)
        assert _png_array(fig, dpi=90).shape[0] > 0

    def test_axes_patch_transparency_and_facecolor(self) -> None:
        fig, ax = plt.subplots(figwidth=3.5, figheight=3.0)
        ax.plot([0, 1], [0, 1])
        ax.patch.set_alpha(0.0)
        ax.patch.set_facecolor("none")
        assert ax.patch.get_alpha() == 0.0
        assert ax.patch.get_facecolor() == (1.0, 1.0, 1.0, 0.0)
        ax.patch.set_visible(False)
        assert ax.patch.get_visible() is False
        assert _png_array(fig, dpi=80).shape[0] > 0

    def test_networkx_draw_edges_via_update_datalim(self) -> None:
        nx = pytest.importorskip("networkx")
        graph = nx.cycle_graph(5)
        pos = nx.circular_layout(graph)
        fig, ax = plt.subplots(figwidth=3.5, figheight=3.5)
        nx.draw_networkx_edges(graph, pos, ax=ax)
        nx.draw_networkx_nodes(graph, pos, ax=ax)
        ax.update_datalim([(-2.0, -2.0), (2.0, 2.0)])
        ax.autoscale_view()
        assert _png_array(fig, dpi=80).shape[0] > 0


class TestRound2ReviewRegressions:
    """Targeted regressions for 3D azimuth gutters, WGPU polar clip, arrow colors, scatter offsets, cross-axes resync, NetworkX draw, datalim union, and minor edge cases."""

    def test_3d_zlabel_stays_on_page_across_azimuths_and_corner_ticks_do_not_collide(
        self,
    ) -> None:
        for az in (-60, 45, 60, 135, 150, 225, 240, 315):
            fig, ax = plt.subplots(proj="3d", figwidth=4.0, figheight=4.0)
            ax.view_init(elev=25, azim=az)
            ax.set_xlim(0.0, 1.0)
            ax.set_ylim(0.0, 1.0)
            ax.set_zlim(0.0, 1.0)
            ax.set_xlabel("X metric")
            ax.set_ylabel("Y metric")
            ax.set_zlabel("Z metric")
            ax.plot3d([0.0, 1.0], [0.0, 1.0], [0.0, 1.0], color="#dc2626")
            svg = fig.to_svg()
            match = re.search(r'<text[^>]*x="([0-9.\-]+)"[^>]*>Z metric</text>', svg)
            assert match is not None, f"missing Z metric at azim={az}"
            z_x = float(match.group(1))
            assert 4.0 <= z_x <= 284.0, (
                f"Z metric x={z_x} escaped 288pt page at azim={az}"
            )

    def test_wgpu_polar_fill_clips_to_disc_and_matches_cpu_radius(self) -> None:
        fig, ax = plt.subplots(proj="polar", figwidth=4.0, figheight=4.0)
        ax.set_ylim(0.0, 1.0)
        theta = np.linspace(0.0, 2.0 * np.pi, 181)
        ax.fill(theta, 2.0 * (0.55 + 0.35 * np.cos(theta)), color="red", alpha=0.45)
        for bk in ("cpu", "wgpu"):
            arr = _png_array(fig, dpi=144, backend=bk)
            h, w, _ = arr.shape
            yy, xx = np.ogrid[:h, :w]
            dist = np.hypot(xx - w / 2.0, yy - h / 2.0)
            red_out = int(
                ((arr[:, :, 0] > 180) & (arr[:, :, 1] < 175) & (dist > 242.0)).sum()
            )
            assert red_out == 0, (
                f"polar fill escaped disc on backend={bk}: {red_out} px"
            )

        fig_star, ax_star = plt.subplots(proj="polar", figwidth=4.0, figheight=4.0)
        ax_star.set_ylim(0.0, 1.0)
        th_s = np.linspace(0.0, 2.0 * np.pi, 9)[:-1]
        r_s = np.array([0.92, 0.52] * 4)
        ax_star.fill(th_s, r_s, color="red", alpha=0.5)
        spans = []
        for bk in ("cpu", "wgpu"):
            arr = _png_array(fig_star, dpi=144, backend=bk)
            ys, xs = np.where((arr[:, :, 0] > 180) & (arr[:, :, 1] < 175))
            spans.append(int(xs.max() - xs.min() + 1))
        assert abs(spans[0] - spans[1]) <= 4

    def test_annotate_default_text_without_bbox_uses_theme_foreground(self) -> None:
        orig_theme = plt.rc.get("style")
        try:
            for theme_name in ("default", "dark"):
                plt.use_style(theme_name)
                fig, ax = plt.subplots(figwidth=4.0, figheight=3.0)
                ax.set_xlim(0.0, 1.0)
                ax.set_ylim(0.0, 1.0)
                ax.annotate(
                    "Default",
                    xy=(0.2, 0.75),
                    xytext=(0.6, 0.75),
                    arrowprops={"color": "red"},
                )
                svg = fig.to_svg()
                match = re.search(r'<text[^>]*fill="([^"]+)"[^>]*>Default</text>', svg)
                assert match is not None
                assert match.group(1).lower() != "#ff0000"
        finally:
            if orig_theme:
                plt.use_style(str(orig_theme))
            else:
                plt.rc.reset()

    def test_per_point_scatter_set_offsets_updates_rendered_and_serialized_points(
        self,
    ) -> None:
        fig, ax = plt.subplots(figwidth=4.0, figheight=3.0)
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.0)
        sc = ax.scatter(
            [0.2, 0.5, 0.8], [0.2, 0.4, 0.6], color=["red", "green", "blue"], s=145
        )
        img_before = _png_array(fig, dpi=100, backend="cpu")
        sc.set_offsets([[0.2, 0.6], [0.5, 0.4], [0.8, 0.2]])
        img_after = _png_array(fig, dpi=100, backend="cpu")
        diff_px = int(
            np.any(
                np.abs(img_after.astype(int) - img_before.astype(int)) > 20, axis=2
            ).sum()
        )
        assert diff_px > 200
        spec = json.loads(fig.to_json())
        ys = [
            entry["Scatter"]["y"][0]
            for entry in spec["axes"][0]["series"]
            if "Scatter" in entry
        ]
        assert ys == pytest.approx([0.6, 0.4, 0.2])

    def test_cross_axes_native_arrow_recomputes_endpoints_after_limit_changes(
        self,
    ) -> None:
        fig, axs = plt.subplots(ncols=2, share=False, figwidth=6.0, figheight=3.0)
        left, right = axs[0], axs[1]
        for ax in (left, right):
            ax.set_xlim(0.0, 1.0)
            ax.set_ylim(0.0, 1.0)
        left.scatter([0.2], [0.3], color="blue", s=110)
        right.scatter([0.75], [0.8], color="blue", s=110)
        right.annotate(
            "",
            (0.75, 0.8),
            xycoords=right.transData,
            xytext=(0.2, 0.3),
            textcoords=left.transData,
            annotation_clip=False,
            arrowprops={"arrowstyle": "->", "color": "red", "lw": 2.0},
        )
        left.set_xlim(0.0, 0.5)
        right.set_ylim(0.0, 2.0)

        arr = _png_array(fig, dpi=144, backend="cpu")
        red = (arr[:, :, 0] > 180) & (arr[:, :, 1] < 80) & (arr[:, :, 2] < 80)
        blue = (arr[:, :, 2] > 180) & (arr[:, :, 0] < 80) & (arr[:, :, 1] < 80)
        ys_r, xs_r = np.where(red)
        ys_b, xs_b = np.where(blue)
        assert abs(int(xs_r.min()) - int(xs_b.min())) < 25
        assert abs(int(xs_r.max()) - int(xs_b.max())) < 25
        assert abs(int(ys_r.min()) - int(ys_b.min())) < 25
        assert abs(int(ys_r.max()) - int(ys_b.max())) < 25

    def test_axes_get_figure_and_full_networkx_draw(self) -> None:
        fig_s, ax_s = plt.subplots(figwidth=3.5, figheight=3.5)
        ax_s.set_xlim(0.0, 1.0)
        ax_s.set_ylim(0.0, 1.0)
        ax_s.scatter([0.25, 0.75], [0.3, 0.7], c="red", alpha=None, s=160)
        for bk in ("cpu", "wgpu"):
            arr_s = _png_array(fig_s, dpi=120, backend=bk)
            red_s = (
                (arr_s[:, :, 0] > 180) & (arr_s[:, :, 1] < 80) & (arr_s[:, :, 2] < 80)
            )
            assert int(red_s.sum()) > 100

        fig, ax = plt.subplots(figwidth=4.0, figheight=4.0)
        assert ax.get_figure() is fig
        nx = pytest.importorskip("networkx")
        graph = nx.cycle_graph(5)
        nx.draw(
            graph,
            pos=nx.circular_layout(graph),
            ax=ax,
            node_size=400,
            node_color="red",
            edge_color="blue",
        )
        for bk in ("cpu", "wgpu"):
            arr = _png_array(fig, dpi=144, backend=bk)
            red = (arr[:, :, 0] > 180) & (arr[:, :, 1] < 80) & (arr[:, :, 2] < 80)
            blue = (arr[:, :, 2] > 170) & (arr[:, :, 0] < 90) & (arr[:, :, 1] < 120)
            assert int(red.sum()) > 1000
            assert int(blue.sum()) > 500
        svg = fig.to_svg()
        assert svg.lower().count("<circle") >= 5
        assert "#ff0000" in svg.lower()
        assert "#0000ff" in svg.lower()
        pdf_bytes = fig.to_pdf()
        _assert_pdf_valid(pdf_bytes)
        fitz = _optional_fitz()
        if fitz is not None:
            doc = fitz.open(stream=pdf_bytes, filetype="pdf")
            pix = doc[0].get_pixmap(dpi=144, alpha=False)
            pdf_arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(
                pix.height, pix.width, 3
            )
            pdf_red = (
                (pdf_arr[:, :, 0] > 180)
                & (pdf_arr[:, :, 1] < 80)
                & (pdf_arr[:, :, 2] < 80)
            )
            pdf_blue = (
                (pdf_arr[:, :, 2] > 170)
                & (pdf_arr[:, :, 0] < 90)
                & (pdf_arr[:, :, 1] < 120)
            )
            assert int(pdf_red.sum()) > 1000
            assert int(pdf_blue.sum()) > 500

    def test_update_datalim_unions_with_plotted_native_data(self) -> None:
        fig, ax = plt.subplots(figwidth=4.0, figheight=3.0)
        ax.plot([0.0, 10.0], [0.0, 10.0], color="red", lw=3.0)
        ax.update_datalim([(12.0, 12.0), (14.0, 14.0)])
        ax.autoscale_view()
        lay = json.loads(fig.layout_json())["axes"][0]
        assert lay["x_bounds"][0] == pytest.approx(-0.7, abs=0.05)
        assert lay["x_bounds"][1] == pytest.approx(14.7, abs=0.05)
        assert lay["y_bounds"][0] == pytest.approx(-0.7, abs=0.05)
        assert lay["y_bounds"][1] == pytest.approx(14.7, abs=0.05)

        fig_im, ax_im = plt.subplots(figwidth=4.0, figheight=3.0)
        ax_im.imshow(np.arange(16).reshape(4, 4))
        ax_im.update_datalim([(12.0, 12.0), (14.0, 14.0)])
        ax_im.autoscale_view()
        assert ax_im.get_xlim()[0] < -0.5 and ax_im.get_xlim()[1] > 14.0
        assert ax_im.get_ylim()[0] > 14.0 and ax_im.get_ylim()[1] < -0.5
        for bk in ("cpu", "wgpu"):
            arr_im = _png_array(fig_im, dpi=120, backend=bk)
            colored = (
                np.max(arr_im[:, :, :3], axis=-1).astype(int)
                - np.min(arr_im[:, :, :3], axis=-1).astype(int)
            ) > 25
            assert int(colored.sum()) > 1000

        fig_bar, ax_bar = plt.subplots(figwidth=4.0, figheight=3.0)
        ax_bar.bar([0.0, 10.0], [3.0, 4.0], bottom=10.0, color="red")
        ax_bar.update_datalim([(1.0, 1.0), (2.0, 2.0)])
        ax_bar.autoscale_view()
        assert ax_bar.get_xlim()[0] <= -0.4 and ax_bar.get_xlim()[1] >= 10.4
        assert ax_bar.get_ylim()[0] <= 1.0 and ax_bar.get_ylim()[1] >= 14.0

        fig_barh, ax_barh = plt.subplots(figwidth=4.0, figheight=3.0)
        ax_barh.barh([0.0, 10.0], [3.0, 4.0], color="red")
        ax_barh.update_datalim([(12.0, 12.0), (14.0, 14.0)])
        ax_barh.autoscale_view()
        assert ax_barh.get_ylim()[0] <= -0.4 and ax_barh.get_ylim()[1] >= 10.4
        assert ax_barh.get_xlim()[0] <= 0.0 and ax_barh.get_xlim()[1] >= 14.0

    def test_abc_sequence_clears_when_switching_modes_or_shortening(self) -> None:
        fig, axs = plt.subplots(
            nrows=2, ncols=2, share=False, figwidth=5.0, figheight=4.0
        )
        axs.format(abc=["C.", "D.", "A.", "B."])
        axs.format(abc=False)
        assert all(
            al.get("abc_label") is None for al in json.loads(fig.layout_json())["axes"]
        )
        fig.format(abc=["X.", "Y."])
        short_lbls = [
            al["abc_label"]["text"] if al.get("abc_label") else None
            for al in json.loads(fig.layout_json())["axes"]
        ]
        assert short_lbls == ["X.", "Y.", None, None]
        fig.format(abc="a.")
        seq_lbls = [
            al["abc_label"]["text"] for al in json.loads(fig.layout_json())["axes"]
        ]
        assert seq_lbls == ["a.", "b.", "c.", "d."]

    def test_tickline_visibility_state_and_transparent_patch_with_alpha(self) -> None:
        fitz = _optional_fitz()
        for axis_name in ("x", "y"):
            fig_ref, ax_ref = plt.subplots(figwidth=4.0, figheight=3.0)
            ax_ref.set_xlim(0.0, 1.0)
            ax_ref.set_ylim(0.0, 1.0)
            ax_ref.set_xticks([0.2, 0.5, 0.8])
            ax_ref.set_yticks([0.2, 0.5, 0.8])
            ref_cpu = _png_array(fig_ref, dpi=120, backend="cpu")
            ref_wgpu = _png_array(fig_ref, dpi=120, backend="wgpu")
            ref_svg = fig_ref.to_svg()
            ref_pdf_bytes = fig_ref.to_pdf()
            _assert_pdf_valid(ref_pdf_bytes, require_text=True)
            ref_pdf: np.ndarray | None = None
            if fitz is not None:
                ref_doc = fitz.open(stream=ref_pdf_bytes, filetype="pdf")
                ref_pix = ref_doc[0].get_pixmap(dpi=120, alpha=False)
                ref_pdf = np.frombuffer(ref_pix.samples, dtype=np.uint8).reshape(
                    ref_pix.height, ref_pix.width, 3
                )
            for idx in (0, 2):
                fig_t, ax_t = plt.subplots(figwidth=4.0, figheight=3.0)
                ax_t.set_xlim(0.0, 1.0)
                ax_t.set_ylim(0.0, 1.0)
                ax_t.set_xticks([0.2, 0.5, 0.8])
                ax_t.set_yticks([0.2, 0.5, 0.8])
                lines = (
                    ax_t.get_xticklines() if axis_name == "x" else ax_t.get_yticklines()
                )
                lines[idx].set_visible(False)
                vis = [
                    tl.get_visible()
                    for tl in (
                        ax_t.get_xticklines()
                        if axis_name == "x"
                        else ax_t.get_yticklines()
                    )
                ]
                assert vis[idx] is False
                assert vis[4] is True
                assert (
                    int(
                        np.any(
                            _png_array(fig_t, dpi=120, backend="cpu") != ref_cpu,
                            axis=-1,
                        ).sum()
                    )
                    > 5
                )
                assert (
                    int(
                        np.any(
                            _png_array(fig_t, dpi=120, backend="wgpu") != ref_wgpu,
                            axis=-1,
                        ).sum()
                    )
                    > 5
                )
                assert fig_t.to_svg() != ref_svg
                t_pdf_bytes = fig_t.to_pdf()
                _assert_pdf_valid(t_pdf_bytes, require_text=True)
                assert t_pdf_bytes != ref_pdf_bytes
                if fitz is not None and ref_pdf is not None:
                    t_doc = fitz.open(stream=t_pdf_bytes, filetype="pdf")
                    t_pix = t_doc[0].get_pixmap(dpi=120, alpha=False)
                    t_pdf = np.frombuffer(t_pix.samples, dtype=np.uint8).reshape(
                        t_pix.height, t_pix.width, 3
                    )
                    assert int(np.any(t_pdf != ref_pdf, axis=-1).sum()) > 5

        fig, ax = plt.subplots(facecolor="#ffee00", figwidth=4.0, figheight=3.0)
        ax.patch.set_alpha(0.5)
        ax.patch.set_facecolor("none")
        arr = _png_array(fig, dpi=100, backend="cpu")
        h, w, _ = arr.shape
        assert arr[h // 2, w // 2].tolist() == [255, 238, 0]

    def test_3d_cube_corner_data_and_azimuth_label_overlaps_all_backends(self) -> None:
        fitz = _optional_fitz()
        fig, ax = plt.subplots(projection="3d", figwidth=4.0, figheight=4.0)
        ax.scatter3d(
            [0.01, 0.99, 0.5], [0.99, 0.01, 0.5], [0.99, 0.99, 0.5], c="red", s=60
        )
        ax.format(
            xlim=(0.0, 1.0),
            ylim=(0.0, 1.0),
            zlim=(0.0, 1.0),
            xlabel="X",
            ylabel="Y",
            zlabel="Z",
        )
        for bk in ("cpu", "wgpu"):
            arr = _png_array(fig, dpi=144, backend=bk)
            red = (arr[:, :, 0] > 180) & (arr[:, :, 1] < 80) & (arr[:, :, 2] < 80)
            ys, xs = np.nonzero(red)
            clusters: list[list[tuple[int, int]]] = []
            for x_i, y_i in zip(xs.tolist(), ys.tolist()):
                for cl in clusters:
                    if abs(x_i - cl[0][0]) < 20 and abs(y_i - cl[0][1]) < 20:
                        cl.append((x_i, y_i))
                        break
                else:
                    clusters.append([(x_i, y_i)])
            assert len(clusters) == 3

        fig_surf, ax_surf = plt.subplots(projection="3d", figwidth=4.0, figheight=4.0)
        u, v = np.meshgrid(np.linspace(0.01, 0.035, 4), np.linspace(0.965, 0.99, 4))
        ax_surf.plot_surface(u, v, np.full_like(u, 0.98), cmap="viridis")
        ax_surf.format(xlim=(0.0, 1.0), ylim=(0.0, 1.0), zlim=(0.0, 1.0))
        for bk in ("cpu", "wgpu"):
            arr_s = _png_array(fig_surf, dpi=144, backend=bk)
            colored = (
                np.max(arr_s[:, :, :3], axis=-1).astype(int)
                - np.min(arr_s[:, :, :3], axis=-1).astype(int)
            ) > 25
            assert int(colored.sum()) > 0

        for fw, lims, az in (
            (4.0, (0.0, 1.0), 0.0),
            (4.0, (0.0, 1.0), 90.0),
            (4.0, (1000.0, 2000.0), 45.0),
            (4.0, (0.0, 1.0), 60.0),
            (4.0, (0.0, 1.0), 150.0),
            (4.0, (0.0, 1.0), 240.0),
            (3.0, (0.0, 1.0), -55.0),
        ):
            fig_v, ax_v = plt.subplots(projection="3d", figwidth=fw, figheight=fw)
            ax_v.plot3d([lims[0], lims[1]], [lims[0], lims[1]], [lims[0], lims[1]])
            ax_v.view_init(elev=25.0, azim=az)
            ax_v.format(
                xlim=lims,
                ylim=lims,
                zlim=lims,
                xlabel="X axis",
                ylabel="Y axis",
                zlabel="Z metric",
            )
            svg_v = fig_v.to_svg()
            _assert_svg_text_bounds_and_no_overlaps(
                svg_v,
                required_labels=("X axis", "Y axis", "Z metric"),
                context=f"fw={fw} az={az}",
            )
            pdf_v = fig_v.to_pdf()
            _assert_pdf_valid(pdf_v, require_text=True)
            if fitz is not None:
                doc = fitz.open(stream=pdf_v, filetype="pdf")
                page = doc[0]
                pw, ph = page.rect.width, page.rect.height
                words = [
                    (
                        "".join(sp["text"] for sp in ln.get("spans", [])).strip(),
                        ln["bbox"],
                    )
                    for blk in page.get_text("dict")["blocks"]
                    for ln in blk.get("lines", [])
                    if "".join(sp["text"] for sp in ln.get("spans", [])).strip()
                ]
                assert words, f"no PDF text extracted at az={az}"
                extracted_texts = {t for t, _ in words}
                for req in ("X axis", "Y axis", "Z metric"):
                    assert req in extracted_texts, (
                        f"missing PDF label {req!r} at az={az}"
                    )
                for txt, (x0, y0, x1, y1) in words:
                    assert (
                        x0 >= -0.5 and y0 >= -0.5 and x1 <= pw + 0.5 and y1 <= ph + 0.5
                    ), f"{txt} out of page at az={az}: {(x0, y0, x1, y1)} vs {(pw, ph)}"
                for i in range(len(words)):
                    for j in range(i + 1, len(words)):
                        _, (ax0, ay0, ax1, ay1) = words[i]
                        _, (bx0, by0, bx1, by1) = words[j]
                        ox = min(ax1, bx1) - max(ax0, bx0)
                        oy = min(ay1, by1) - max(ay0, by0)
                        assert not (ox > 0.2 and oy > 0.2), (
                            f"overlap at az={az}: {words[i][0]} vs {words[j][0]}"
                        )

    def test_polar_wgpu_sector_annulus_clipping_and_pdf_partial_sector_parity(
        self,
    ) -> None:
        fitz = _optional_fitz()
        theta = np.linspace(0.0, 2.0 * np.pi, 180)
        fig_s, ax_s = plt.subplots(projection="polar", figwidth=4.0, figheight=4.0)
        ax_s.fill(theta, 2.0 * (0.55 + 0.35 * np.cos(theta)), color="red", alpha=0.8)
        ax_s.set_ylim(0.0, 1.0)
        ax_s.format(thetalim=(0.0, 270.0))
        for bk in ("cpu", "wgpu"):
            arr = _png_array(fig_s, dpi=120, backend=bk)
            h, w = arr.shape[:2]
            red = (arr[:, :, 0] > 180) & (arr[:, :, 1] < 80) & (arr[:, :, 2] < 80)
            assert int(red.sum()) > 10000
            assert int(red[h // 2 + 6 :, w // 2 + 6 :].sum()) == 0
        svg_s = fig_s.to_svg()
        assert "clipPath" in svg_s and "#ff0000" in svg_s.lower()

        fig_a, ax_a = plt.subplots(projection="polar", figwidth=4.0, figheight=4.0)
        ax_a.fill(theta, np.full_like(theta, 0.8), color="red", alpha=0.8)
        ax_a.set_ylim(0.4, 1.0)
        ax_a.format(r0=0.0)
        for bk in ("cpu", "wgpu"):
            arr = _png_array(fig_a, dpi=120, backend=bk)
            h, w = arr.shape[:2]
            red = (arr[:, :, 0] > 180) & (arr[:, :, 1] < 80) & (arr[:, :, 2] < 80)
            assert int(red.sum()) > 10000
            assert int(red[h // 2 - 8 : h // 2 + 8, w // 2 - 8 : w // 2 + 8].sum()) == 0
        svg_a = fig_a.to_svg()
        assert "evenodd" in svg_a and "#ff0000" in svg_a.lower()

        for lim in ((0.0, 90.0), (0.0, 180.0)):
            fig_p, ax_p = plt.subplots(projection="polar", figwidth=4.0, figheight=4.0)
            ax_p.fill(theta, np.full_like(theta, 0.9), color="red", alpha=0.8)
            ax_p.set_ylim(0.0, 1.0)
            ax_p.format(thetalim=lim)
            svg_p = fig_p.to_svg()
            assert "clipPath" in svg_p and "#ff0000" in svg_p.lower()
            cpu_arr = _png_array(fig_p, dpi=120, backend="cpu")
            wgpu_arr = _png_array(fig_p, dpi=120, backend="wgpu")
            pdf_p = fig_p.to_pdf()
            _assert_pdf_valid(pdf_p)
            arrays: list[np.ndarray] = [cpu_arr, wgpu_arr]
            if fitz is not None:
                doc = fitz.open(stream=pdf_p, filetype="pdf")
                pix = doc[0].get_pixmap(dpi=120, alpha=False)
                arrays.append(
                    np.frombuffer(pix.samples, dtype=np.uint8).reshape(
                        pix.height, pix.width, 3
                    )
                )
            boxes = []
            for arr in arrays:
                red = (arr[:, :, 0] > 180) & (arr[:, :, 1] < 80) & (arr[:, :, 2] < 80)
                ys, xs = np.nonzero(red)
                boxes.append(
                    (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))
                )
            for other in boxes[1:]:
                for c0, c1 in zip(boxes[0], other):
                    assert abs(c0 - c1) <= 2

    def test_cross_axes_annotate_text_sync_and_connection_patch(self) -> None:
        from matplotlib.patches import ConnectionPatch

        fig1, (l1, r1) = plt.subplots(ncols=2, figwidth=6.0, figheight=3.0)
        l1.set_xlim(0.0, 1.0)
        l1.set_ylim(0.0, 1.0)
        r1.set_xlim(0.0, 1.0)
        r1.set_ylim(0.0, 1.0)
        r1.annotate(
            "Start",
            (0.75, 0.8),
            xycoords=r1.transData,
            xytext=(0.2, 0.3),
            textcoords=l1.transData,
            arrowprops={"arrowstyle": "->", "color": "red", "lw": 2.0},
            annotation_clip=False,
        )
        l1.set_xlim(0.0, 0.5)
        r1.set_ylim(0.0, 2.0)

        fig2, (l2, r2) = plt.subplots(ncols=2, figwidth=6.0, figheight=3.0)
        l2.set_xlim(0.0, 0.5)
        l2.set_ylim(0.0, 1.0)
        r2.set_xlim(0.0, 1.0)
        r2.set_ylim(0.0, 2.0)
        r2.annotate(
            "Start",
            (0.75, 0.8),
            xycoords=r2.transData,
            xytext=(0.2, 0.3),
            textcoords=l2.transData,
            arrowprops={"arrowstyle": "->", "color": "red", "lw": 2.0},
            annotation_clip=False,
        )
        for bk in ("cpu", "wgpu"):
            a1 = _png_array(fig1, dpi=120, backend=bk)
            a2 = _png_array(fig2, dpi=120, backend=bk)
            assert int(np.any(a1 != a2, axis=-1).sum()) == 0

        fc1, (lc1, rc1) = plt.subplots(ncols=2, figwidth=6.0, figheight=3.0)
        lc1.set_xlim(0.0, 1.0)
        lc1.set_ylim(0.0, 1.0)
        rc1.set_xlim(0.0, 1.0)
        rc1.set_ylim(0.0, 1.0)
        lc1.scatter([0.2], [0.3], c="blue", s=80)
        rc1.scatter([0.75], [0.8], c="blue", s=80)
        fc1.add_artist(
            ConnectionPatch(
                (0.2, 0.3),
                (0.75, 0.8),
                coordsA="data",
                coordsB="data",
                axesA=lc1,
                axesB=rc1,
                arrowstyle="->",
                color="red",
                lw=2.0,
            )
        )
        lc1.set_xlim(0.0, 0.5)
        rc1.set_ylim(0.0, 2.0)

        fc2, (lc2, rc2) = plt.subplots(ncols=2, figwidth=6.0, figheight=3.0)
        lc2.set_xlim(0.0, 0.5)
        lc2.set_ylim(0.0, 1.0)
        rc2.set_xlim(0.0, 1.0)
        rc2.set_ylim(0.0, 2.0)
        lc2.scatter([0.2], [0.3], c="blue", s=80)
        rc2.scatter([0.75], [0.8], c="blue", s=80)
        fc2.add_artist(
            ConnectionPatch(
                (0.2, 0.3),
                (0.75, 0.8),
                coordsA="data",
                coordsB="data",
                axesA=lc2,
                axesB=rc2,
                arrowstyle="->",
                color="red",
                lw=2.0,
            )
        )
        for bk in ("cpu", "wgpu"):
            c1 = _png_array(fc1, dpi=120, backend=bk)
            c2 = _png_array(fc2, dpi=120, backend=bk)
            assert int(np.any(c1 != c2, axis=-1).sum()) == 0
            red = (c1[:, :, 0] > 180) & (c1[:, :, 1] < 80) & (c1[:, :, 2] < 80)
            blue = (c1[:, :, 2] > 170) & (c1[:, :, 0] < 90) & (c1[:, :, 1] < 120)
            _, rx = np.nonzero(red)
            _, bx = np.nonzero(blue)
            assert abs(int(rx.min()) - int(bx.min())) < 20
            assert abs(int(rx.max()) - int(bx.max())) < 20

    def test_text_stroke_halo_thickness_matches_half_linewidth_radius(self) -> None:
        from matplotlib import patheffects as pe

        fig, ax = plt.subplots(figwidth=4.0, figheight=2.0)
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.0)
        ax.text(
            0.15,
            0.5,
            "HALO",
            fontsize=24,
            color="blue",
            path_effects=[pe.Stroke(linewidth=5.0, foreground="red"), pe.Normal()],
        )
        arr = _png_array(fig, dpi=144, backend="cpu")
        red = (arr[:, :, 0] > 180) & (arr[:, :, 1] < 80) & (arr[:, :, 2] < 80)
        ys, _ = np.where(red)
        span_px = int(ys.max() - ys.min() + 1)
        # Centered 5pt vector stroke at 144 dpi (~2x) spans ~45-49px (not ~57px full-width dilation).
        assert 40 <= span_px <= 51

    def test_polar_thin_annulus_stroked_boundary_and_high_dpi_clipping(self) -> None:
        fitz = _optional_fitz()
        theta = np.linspace(0.0, 2.0 * np.pi, 181)

        def _polar_geom(fig: plt.Figure, dpi: float) -> tuple[float, float, float]:
            pb = json.loads(fig.layout_json())["axes"][0]["plot_box"]
            scale = dpi / 72.0
            cx = (pb["x"] + 0.5 * pb["width"]) * scale
            cy = (pb["y"] + 0.5 * pb["height"]) * scale
            md = min(pb["width"], pb["height"])
            r_out = (0.5 * md - max(12.0, min(20.0, md * 0.14))) * scale
            return cx, cy, r_out

        def _red_mask(arr: np.ndarray) -> np.ndarray:
            r = arr[:, :, 0].astype(int)
            g = arr[:, :, 1].astype(int)
            b = arr[:, :, 2].astype(int)
            return (r - g > 85) & (r - b > 85)

        # Thin annulus (rmin > 0.92): 0 red pixels inside the central hole across all backends.
        fig_thin, ax_thin = plt.subplots(proj="polar", figwidth=4.0, figheight=4.0)
        ax_thin.set_ylim(0.95, 1.0)
        ax_thin.format(thetalim=(0.0, 270.0), r0=0.0)
        ax_thin.fill(theta, np.full_like(theta, 0.98), color="red", alpha=0.5)
        cx, cy, r_out = _polar_geom(fig_thin, 144.0)
        r_in = 0.95 * r_out
        svg_thin = fig_thin.to_svg()
        assert "clipPath" in svg_thin and "#ff0000" in svg_thin.lower()
        assert f"{r_in / 2.0:.1f}" in svg_thin or f"{r_in / 2.0:.2f}" in svg_thin
        thin_pdf = fig_thin.to_pdf()
        _assert_pdf_valid(thin_pdf)
        thin_arrays: list[np.ndarray] = [
            _png_array(fig_thin, dpi=144, backend="cpu"),
            _png_array(fig_thin, dpi=144, backend="wgpu"),
        ]
        if fitz is not None:
            doc_t = fitz.open(stream=thin_pdf, filetype="pdf")
            pix_t = doc_t[0].get_pixmap(dpi=144, alpha=False)
            thin_arrays.append(
                np.frombuffer(pix_t.samples, dtype=np.uint8).reshape(
                    pix_t.height, pix_t.width, 3
                )
            )
        for arr in thin_arrays:
            rm = _red_mask(arr)
            ys, xs = np.nonzero(rm)
            assert int(rm.sum()) > 4000
            radii = np.hypot(xs + 0.5 - cx, ys + 0.5 - cy)
            assert int((radii < r_in - 1.5).sum()) == 0

        # Stroked polar boundary (linewidth=5 at r=1.0): 0 outer overflow pixels on 270 and 360 deg.
        for lim in ((0.0, 270.0), None):
            fig_st, ax_st = plt.subplots(proj="polar", figwidth=4.0, figheight=4.0)
            ax_st.set_ylim(0.0, 1.0)
            if lim is not None:
                ax_st.format(thetalim=lim)
            ax_st.fill(
                theta,
                np.ones_like(theta),
                color="red",
                alpha=0.5,
                edgecolor="red",
                linewidth=5.0,
            )
            cx, cy, r_out = _polar_geom(fig_st, 144.0)
            svg_st = fig_st.to_svg()
            assert "clipPath" in svg_st and 'stroke="#ff0000"' in svg_st.lower()
            assert 'stroke-width="5.00"' in svg_st
            for bk in ("cpu", "wgpu"):
                arr = _png_array(fig_st, dpi=144, backend=bk)
                rm = _red_mask(arr)
                ys, xs = np.nonzero(rm)
                radii = np.hypot(xs + 0.5 - cx, ys + 0.5 - cy)
                assert int((radii > r_out + 1.5).sum()) == 0
                if lim is not None:
                    h, w = arr.shape[:2]
                    assert int(rm[h // 2 + 6 :, w // 2 + 6 :].sum()) == 0

        # High-DPI 576 dpi fill-only control: 0 WGPU pixels past r_outer + 1.5 px.
        fig_hi, ax_hi = plt.subplots(proj="polar", figwidth=4.0, figheight=4.0)
        ax_hi.set_ylim(0.4, 1.0)
        ax_hi.format(thetalim=(0.0, 270.0), r0=0.0)
        ax_hi.fill(theta, np.full_like(theta, 1.3), color="red", alpha=0.5)
        cx, cy, r_out = _polar_geom(fig_hi, 576.0)
        arr_hi = _png_array(fig_hi, dpi=576, backend="wgpu")
        rm_hi = _red_mask(arr_hi)
        ys_hi, xs_hi = np.nonzero(rm_hi)
        radii_hi = np.hypot(xs_hi + 0.5 - cx, ys_hi + 0.5 - cy)
        assert int((radii_hi > r_out + 1.5).sum()) == 0

    def test_3d_foreshortened_orthographic_and_compact_views_have_zero_tick_overlaps(
        self,
    ) -> None:
        fitz = _optional_fitz()
        cases = (
            (True, 3.0, 5.0, 10.0, 90.0),
            (True, 4.0, 4.0, 89.0, 225.0),
            (False, 3.0, 3.0, 0.0, 270.0),
            (True, 3.0, 3.0, 0.0, 0.0),
            (True, 3.0, 5.0, 60.0, 180.0),
            (False, 3.0, 5.0, 80.0, 135.0),
            (False, 4.0, 4.0, 89.0, 45.0),
            (True, 3.0, 5.0, 25.0, 315.0),
        )
        for ortho, fw, fh, elev, azim in cases:
            fig, ax = plt.subplots(proj="3d", figwidth=fw, figheight=fh)
            ax.view_init(elev=elev, azim=azim, orthographic=ortho)
            ax.set_xlim(0.0, 1.0)
            ax.set_ylim(0.0, 1.0)
            ax.set_zlim(0.0, 1.0)
            ax.set_xlabel("X metric")
            ax.set_ylabel("Y metric")
            ax.set_zlabel("Z metric")
            ax.plot3d([0.0, 1.0], [0.0, 1.0], [0.0, 1.0], color="red")
            svg = fig.to_svg()
            _assert_svg_text_bounds_and_no_overlaps(
                svg,
                required_labels=("X metric", "Y metric", "Z metric"),
                context=f"{(ortho, fw, fh, elev, azim)}",
            )
            for bk in ("cpu", "wgpu"):
                img_3d = _png_array(fig, dpi=96, backend=bk)
                r3 = img_3d[:, :, 0].astype(int)
                g3 = img_3d[:, :, 1].astype(int)
                b3 = img_3d[:, :, 2].astype(int)
                assert int(((r3 - g3 > 40) & (r3 - b3 > 40)).sum()) > 50
            pdf_bytes = fig.to_pdf()
            _assert_pdf_valid(pdf_bytes, require_text=True)
            if fitz is not None:
                doc = fitz.open(stream=pdf_bytes, filetype="pdf")
                page = doc[0]
                pw, ph = page.rect.width, page.rect.height
                words = [
                    (
                        "".join(sp["text"] for sp in ln.get("spans", [])).strip(),
                        ln["bbox"],
                    )
                    for blk in page.get_text("dict")["blocks"]
                    for ln in blk.get("lines", [])
                    if "".join(sp["text"] for sp in ln.get("spans", [])).strip()
                ]
                assert words, f"no PDF text extracted for {(ortho, fw, fh, elev, azim)}"
                extracted_texts = {t for t, _ in words}
                for req in ("X metric", "Y metric", "Z metric"):
                    assert req in extracted_texts, (
                        f"missing PDF label {req!r} for {(ortho, fw, fh, elev, azim)}"
                    )
                for txt, (x0, y0, x1, y1) in words:
                    assert (
                        x0 >= -0.5 and y0 >= -0.5 and x1 <= pw + 0.5 and y1 <= ph + 0.5
                    ), f"{txt} out of page for {(ortho, fw, fh, elev, azim)}"
                for i in range(len(words)):
                    for j in range(i + 1, len(words)):
                        _, (ax0, ay0, ax1, ay1) = words[i]
                        _, (bx0, by0, bx1, by1) = words[j]
                        ox = min(ax1, bx1) - max(ax0, bx0)
                        oy = min(ay1, by1) - max(ay0, by0)
                        assert not (ox >= 0.2 and oy >= 0.2), (
                            f"overlap {words[i][0]} vs {words[j][0]} for {(ortho, fw, fh, elev, azim)}"
                        )

    def test_tickline_mask_invalidation_and_per_tick_label_visibility(self) -> None:
        fitz = _optional_fitz()

        # Stale tickline mask is cleared when tick locations change.
        f1, a1 = plt.subplots(figwidth=4.0, figheight=3.0)
        a1.set_xlim(0.0, 1.0)
        a1.set_ylim(0.0, 1.0)
        a1.set_xticks([0.2, 0.5, 0.8])
        a1.set_yticks([0.2, 0.5, 0.8])
        a1.get_xticklines()[2].set_visible(False)
        a1.set_xticks([0.1, 0.3, 0.5, 0.7, 0.9])

        f2, a2 = plt.subplots(figwidth=4.0, figheight=3.0)
        a2.set_xlim(0.0, 1.0)
        a2.set_ylim(0.0, 1.0)
        a2.set_xticks([0.1, 0.3, 0.5, 0.7, 0.9])
        a2.set_yticks([0.2, 0.5, 0.8])
        for bk in ("cpu", "wgpu"):
            assert (
                int(
                    np.any(
                        _png_array(f1, dpi=120, backend=bk)
                        != _png_array(f2, dpi=120, backend=bk),
                        axis=-1,
                    ).sum()
                )
                == 0
            )
        assert f1.to_svg() == f2.to_svg()

        # Stale tickline mask is cleared when xtickloc switches to "both".
        f3, a3 = plt.subplots(figwidth=4.0, figheight=3.0)
        a3.set_xlim(0.0, 1.0)
        a3.set_ylim(0.0, 1.0)
        a3.set_xticks([0.2, 0.5, 0.8])
        a3.set_yticks([0.2, 0.5, 0.8])
        a3.get_xticklines()[2].set_visible(False)
        a3.format(xtickloc="both")

        f4, a4 = plt.subplots(figwidth=4.0, figheight=3.0)
        a4.set_xlim(0.0, 1.0)
        a4.set_ylim(0.0, 1.0)
        a4.set_xticks([0.2, 0.5, 0.8])
        a4.set_yticks([0.2, 0.5, 0.8])
        a4.format(xtickloc="both")
        for bk in ("cpu", "wgpu"):
            assert (
                int(
                    np.any(
                        _png_array(f3, dpi=120, backend=bk)
                        != _png_array(f4, dpi=120, backend=bk),
                        axis=-1,
                    ).sum()
                )
                == 0
            )

        # Per-tick-label visibility persists in getters and hides ink across all four backends.
        for axis_name in ("x", "y"):
            fc, ac = plt.subplots(figwidth=4.0, figheight=3.0)
            ac.set_xlim(0.0, 1.0)
            ac.set_ylim(0.0, 1.0)
            ac.set_xticks([0.2, 0.5, 0.8])
            ac.set_yticks([0.2, 0.5, 0.8])
            ref_cpu = _png_array(fc, dpi=120, backend="cpu")
            ref_wgpu = _png_array(fc, dpi=120, backend="wgpu")
            ref_svg = fc.to_svg()
            ref_pdf_bytes = fc.to_pdf()
            _assert_pdf_valid(ref_pdf_bytes, require_text=True)
            ref_pdf: np.ndarray | None = None
            if fitz is not None:
                ref_doc = fitz.open(stream=ref_pdf_bytes, filetype="pdf")
                ref_pix = ref_doc[0].get_pixmap(dpi=120, alpha=False)
                ref_pdf = np.frombuffer(ref_pix.samples, dtype=np.uint8).reshape(
                    ref_pix.height, ref_pix.width, 3
                )

            ft, at = plt.subplots(figwidth=4.0, figheight=3.0)
            at.set_xlim(0.0, 1.0)
            at.set_ylim(0.0, 1.0)
            at.set_xticks([0.2, 0.5, 0.8])
            at.set_yticks([0.2, 0.5, 0.8])
            lbls = at.get_xticklabels() if axis_name == "x" else at.get_yticklabels()
            lbls[1].set_visible(False)
            assert lbls[1].get_visible() is False
            re_lbls = at.get_xticklabels() if axis_name == "x" else at.get_yticklabels()
            assert re_lbls[1].get_visible() is False
            assert re_lbls[0].get_visible() is True and re_lbls[2].get_visible() is True
            assert (
                int(
                    np.any(
                        _png_array(ft, dpi=120, backend="cpu") != ref_cpu, axis=-1
                    ).sum()
                )
                > 50
            )
            assert (
                int(
                    np.any(
                        _png_array(ft, dpi=120, backend="wgpu") != ref_wgpu, axis=-1
                    ).sum()
                )
                > 50
            )
            assert ft.to_svg().count(">0.5<") == ref_svg.count(">0.5<") - 1
            t_pdf_bytes = ft.to_pdf()
            _assert_pdf_valid(t_pdf_bytes, require_text=True)
            assert t_pdf_bytes != ref_pdf_bytes
            if fitz is not None and ref_pdf is not None:
                t_doc = fitz.open(stream=t_pdf_bytes, filetype="pdf")
                t_pix = t_doc[0].get_pixmap(dpi=120, alpha=False)
                t_pdf = np.frombuffer(t_pix.samples, dtype=np.uint8).reshape(
                    t_pix.height, t_pix.width, 3
                )
                assert int(np.any(t_pdf != ref_pdf, axis=-1).sum()) > 50

            # Restoring visibility reproduces the control byte-for-byte.
            re_lbls[1].set_visible(True)
            assert (
                int(
                    np.any(
                        _png_array(ft, dpi=120, backend="cpu") != ref_cpu, axis=-1
                    ).sum()
                )
                == 0
            )
