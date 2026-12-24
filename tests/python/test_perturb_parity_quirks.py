"""Comprehensive regression tests for PR #37 (`perturb` parity quirks)."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import plotato as plt
import pytest
from PIL import Image
from plotato.tickers import FuncFormatter, MaxNLocator


def _extract_svg_viewbox_wh(svg: str) -> tuple[float, float]:
    m = re.search(r'viewBox="0 0 ([0-9.eE+-]+) ([0-9.eE+-]+)"', svg)
    assert m is not None, "Missing SVG viewBox"
    return float(m.group(1)), float(m.group(2))


class TestMaxNLocatorAndFuncFormatter:
    """`MaxNLocator(integer=True, ...)` & `FuncFormatter` exported from `plotato` and `plotato.tickers`."""

    def test_exports_from_top_level_and_tickers(self) -> None:
        assert plt.MaxNLocator is MaxNLocator
        assert plt.FuncFormatter is FuncFormatter

    def test_maxnlocator_integer_and_options(self) -> None:
        loc_int = MaxNLocator(nbins=5, integer=True)
        ticks = loc_int.tick_values(0.0, 4.0)
        assert ticks == [0.0, 1.0, 2.0, 3.0, 4.0]
        assert all(float(t).is_integer() for t in ticks)

        loc_auto = MaxNLocator(nbins="auto", integer=True)
        ticks_auto = loc_auto.tick_values(0.2, 6.8)
        assert len(ticks_auto) >= 2
        assert all(float(t).is_integer() for t in ticks_auto)
        assert all(0.2 <= t <= 6.8 for t in ticks_auto)

        loc_prune_lo = MaxNLocator(nbins=5, integer=True, prune="lower")
        assert loc_prune_lo.tick_values(0.0, 10.0) == [2.0, 4.0, 6.0, 8.0, 10.0]

        loc_prune_hi = MaxNLocator(nbins=5, integer=True, prune="upper")
        assert loc_prune_hi.tick_values(0.0, 10.0) == [0.0, 2.0, 4.0, 6.0, 8.0]

        loc_prune_both = MaxNLocator(nbins=5, integer=True, prune="both")
        assert loc_prune_both.tick_values(0.0, 10.0) == [2.0, 4.0, 6.0, 8.0]

        loc_sym = MaxNLocator(nbins=4, symmetric=True, integer=True)
        sym_ticks = loc_sym.tick_values(-2.0, 6.0)
        assert sym_ticks[0] == -sym_ticks[-1]
        assert all(float(t).is_integer() for t in sym_ticks)

    def test_maxnlocator_integer_sub_integer_intervals_non_empty(self) -> None:
        loc = MaxNLocator(integer=True)
        # Sub-integer intervals with < min_n_ticks integers fall back to nice fractional ticks
        # (matching Matplotlib's MaxNLocator) rather than returning an empty list.
        ticks_sub = loc.tick_values(0.2, 0.8)
        assert len(ticks_sub) >= 2
        assert all(0.2 - 1e-9 <= t <= 0.8 + 1e-9 for t in ticks_sub)

        ticks_half = loc.tick_values(0.0, 0.5)
        assert len(ticks_half) >= 2
        assert all(0.0 - 1e-9 <= t <= 0.5 + 1e-9 for t in ticks_half)

        # Once >= min_n_ticks integers fit inside [vmin, vmax], ticks are strictly integers.
        ticks_two_ints = loc.tick_values(0.2, 2.8)
        assert ticks_two_ints == [1.0, 2.0]
        assert all(float(t).is_integer() for t in ticks_two_ints)

    def test_funcformatter_1arg_and_2arg_on_axes(self) -> None:
        f2 = FuncFormatter(lambda x, pos: f"t={round(x)}[{pos}]")
        assert f2(2.0, 1) == "t=2[1]"

        f1 = FuncFormatter(lambda x: f"{x:.1f}x")
        assert f1(3.5, 0) == "3.5x"

        fig, ax = plt.subplots()
        ax.plot([0, 1, 2, 3], [0, 1, 4, 9])
        ax.format(xlim=(0, 3), xlocator=MaxNLocator(integer=True))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, pos: f"k={round(x)}"))

        svg = fig.to_svg()
        assert "k=0" in svg
        assert "k=1" in svg
        assert "k=2" in svg
        assert "k=3" in svg
        assert "0.5" not in svg


class TestBarhWidthCompatibility:
    """`barh(y, vals, width=0.6)` (UltraPlot) and `barh(y, vals, height=0.6)` (Matplotlib)."""

    def test_barh_ultraplot_width_and_matplotlib_height_match(self) -> None:
        y = [0, 1, 2]
        vals = [2.0, 4.0, 3.0]

        fig_u, ax_u = plt.subplots()
        ax_u.barh(y, vals, width=0.6)

        fig_m, ax_m = plt.subplots()
        ax_m.barh(y, vals, height=0.6)

        fig_kw, ax_kw = plt.subplots()
        ax_kw.barh(y, width=vals, height=0.6)

        spec_u = json.loads(fig_u.to_json())
        spec_m = json.loads(fig_m.to_json())
        spec_kw = json.loads(fig_kw.to_json())

        assert spec_u["axes"][0]["series"] == spec_m["axes"][0]["series"]
        assert spec_kw["axes"][0]["series"] == spec_m["axes"][0]["series"]
        bar_series = spec_u["axes"][0]["series"][0]["Bar"]
        assert bar_series["horizontal"] is True
        assert bar_series["width"] == pytest.approx(0.6)
        assert "<svg" in fig_u.to_svg()

    def test_barh_keyword_y_x_with_scalar_width(self) -> None:
        fig, ax = plt.subplots()
        ax.barh(y=[0, 1], x=[3.0, 5.0], width=0.6)

        bar_series = json.loads(fig.to_json())["axes"][0]["series"][0]["Bar"]
        assert bar_series["horizontal"] is True
        assert bar_series["heights"] == pytest.approx([3.0, 5.0])
        assert bar_series["width"] == pytest.approx(0.6)
        assert "<svg" in fig.to_svg()


class TestErrorbarExtendedKwargs:
    """`errorbar(fmt=, ecolor=, elinewidth=, capthick=, linestyle=, mfc=, mec=, mew=)`."""

    def test_errorbar_fmt_o_with_ecolor_and_elinewidth(self) -> None:
        x = [1.0, 2.0, 3.0]
        y = [2.0, 3.5, 2.5]
        yerr = [0.3, 0.4, 0.2]

        fig, ax = plt.subplots()
        ax.errorbar(
            x,
            y,
            yerr=yerr,
            fmt="o",
            color="#1144aa",
            ecolor="#dd2222",
            elinewidth=1.5,
            capthick=1.5,
            mfc="#ffffff",
            mec="#1144aa",
            mew=1.2,
            label="Measured",
        )
        ax.legend()

        spec = json.loads(fig.to_json())
        series = spec["axes"][0]["series"]
        # ErrorBar series draws bars only (linewidth=0.0, marker="None")
        eb_list = [s["ErrorBar"] for s in series if "ErrorBar" in s]
        assert len(eb_list) == 1
        assert eb_list[0]["linewidth"] == pytest.approx(0.0)
        assert eb_list[0]["marker"] == "None"

        # Data marker series has linestyle="None", marker="Circle", and legend label
        data_lines = [
            s["Line"]
            for s in series
            if "Line" in s and s["Line"]["label"] == "Measured"
        ]
        assert len(data_lines) == 1
        assert data_lines[0]["linestyle"] == "None"
        assert data_lines[0]["marker"] == "Circle"

        svg = fig.to_svg()
        assert "Measured" in svg
        assert "#dd2222" in svg.lower()
        assert "#1144aa" in svg.lower()

    def test_errorbar_fmt_none_draws_only_errorbars(self) -> None:
        fig, ax = plt.subplots()
        ax.errorbar(
            [1.0, 2.0, 3.0], [1.0, 2.0, 1.5], yerr=0.25, fmt="none", ecolor="#008844"
        )

        spec = json.loads(fig.to_json())
        series = spec["axes"][0]["series"]
        assert len(series) == 1
        assert "ErrorBar" in series[0]
        assert series[0]["ErrorBar"]["linewidth"] == pytest.approx(0.0)
        assert series[0]["ErrorBar"]["marker"] == "None"
        svg = fig.to_svg()
        assert "#008844" in svg.lower()

    def test_errorbar_asymmetric_preserves_exact_y_and_distinct_stem_cap_widths(
        self,
    ) -> None:
        fig, ax = plt.subplots(figsize=(3.5, 3.0))
        ax.errorbar(
            [0.0],
            [0.5],
            yerr=[[0.2], [0.4]],
            fmt="-o",
            color="#1144aa",
            ecolor="#cc0000",
            elinewidth=0.2,
            capthick=3.0,
            capsize=4.0,
        )
        ax.format(xlim=(-1.0, 1.0), ylim=(0.0, 1.0))

        spec = json.loads(fig.to_json())
        eb = spec["axes"][0]["series"][0]["ErrorBar"]
        assert eb["y"] == pytest.approx([0.5])
        assert eb["yerr"] == pytest.approx([0.4])
        assert eb["yerr_low"] == pytest.approx([0.2])
        assert eb["elinewidth"] == pytest.approx(0.2)
        assert eb["capthick"] == pytest.approx(3.0)

        lay = json.loads(fig.layout_json())["axes"][0]
        pb = lay["plot_box"]
        # Marker at y=0.5 in ylim=(0, 1) must sit at exact vertical midpoint of plot_box
        expected_mid_y = pb["y"] + 0.5 * pb["height"]
        expected_top_y = pb["y"] + 0.1 * pb["height"]  # y=0.9
        expected_bot_y = pb["y"] + 0.7 * pb["height"]  # y=0.3

        svg = fig.to_svg()
        m_circle = re.search(
            r'<circle[^>]*\bcy="([^"]+)"[^>]*fill="#1144aa"', svg, re.IGNORECASE
        )
        assert m_circle is not None, "Expected data marker <circle> in SVG"
        assert float(m_circle.group(1)) == pytest.approx(expected_mid_y, abs=1.0)

        # Stem line uses elinewidth=0.2 and spans y=0.3..0.9; caps use capthick=3.0
        stem_m = re.search(
            r'<line[^>]*x1="([^"]+)"[^>]*y1="([^"]+)"[^>]*x2="([^"]+)"[^>]*y2="([^"]+)"[^>]*stroke="#cc0000"[^>]*stroke-width="0\.20?"',
            svg,
            re.IGNORECASE,
        )
        assert stem_m is not None, "Expected red error stem with stroke-width=0.20"
        ys_stem = sorted([float(stem_m.group(2)), float(stem_m.group(4))])
        assert ys_stem[0] == pytest.approx(expected_top_y, abs=1.0)
        assert ys_stem[1] == pytest.approx(expected_bot_y, abs=1.0)

        cap_lines = re.findall(
            r'<line[^>]*stroke="#cc0000"[^>]*stroke-width="3\.00?"',
            svg,
            re.IGNORECASE,
        )
        assert len(cap_lines) >= 2, (
            "Expected top and bottom error caps with stroke-width=3.00"
        )

    def test_errorbar_connecting_line_renders_across_svg_pdf_and_cpu_png(
        self, tmp_path: Path
    ) -> None:
        fig, ax = plt.subplots(figsize=(4.0, 2.5))
        ax.errorbar(
            [0.3, 0.7],
            [0.5, 0.5],
            yerr=0.2,
            fmt="-o",
            color="#cc0000",
            linewidth=2.5,
        )
        ax.format(
            xlim=(0.0, 1.0),
            ylim=(0.0, 1.0),
            spines="none",
            xticks=[],
            yticks=[],
            grid=False,
        )

        svg = fig.to_svg()
        assert re.search(r'<(?:path|line)[^>]*stroke="#cc0000"', svg, re.IGNORECASE), (
            "Expected red connecting line in SVG"
        )

        pdf = fig.to_pdf(compress=False)
        assert pdf.startswith(b"%PDF-")
        pdf_text = pdf.decode("latin1")
        assert "RG" in pdf_text
        # Horizontal connecting stroke between the two points at y = 90 pt
        assert re.search(
            r"[\d.]+\s+90(?:\.0+)?\s+m\s+[\d.]+\s+90(?:\.0+)?\s+l\s+S", pdf_text
        ), "Expected horizontal connecting line stroke in PDF"

        png_path = tmp_path / "eb_conn.png"
        fig.save(png_path, dpi=120, backend="cpu")
        arr = np.asarray(Image.open(png_path).convert("RGBA"))
        h, w = arr.shape[:2]
        # Sample strictly between x=0.42 and x=0.58 (away from markers/bars at 0.3 & 0.7)
        mid_strip = arr[int(h * 0.4) : int(h * 0.6), int(w * 0.44) : int(w * 0.56)]
        red_pixels = int(
            np.count_nonzero((mid_strip[:, :, 0] > 150) & (mid_strip[:, :, 1] < 80))
        )
        assert red_pixels > 10, (
            f"Expected visible connecting line pixels between errorbar points, got {red_pixels}"
        )

    def test_errorbar_small_asymmetric_not_collapsed_to_symmetric(self) -> None:
        fig, ax = plt.subplots()
        ax.errorbar([0.0], [0.5], yerr=[[1e-10], [4e-10]], fmt="-o")

        eb = json.loads(fig.to_json())["axes"][0]["series"][0]["ErrorBar"]
        assert eb["yerr"] == pytest.approx([4e-10], rel=1e-6, abs=0.0)
        assert eb["yerr_low"] == pytest.approx([1e-10], rel=1e-6, abs=0.0)

    def test_errorbar_nan_lower_arm_omitted_and_bounds_not_expanded(self) -> None:
        fig, ax = plt.subplots(figsize=(3.5, 3.0))
        ax.errorbar([0.0], [0.5], yerr=[[np.nan], [0.4]], fmt="o", ecolor="#cc0000")

        spec = json.loads(fig.to_json())
        eb = next(s["ErrorBar"] for s in spec["axes"][0]["series"] if "ErrorBar" in s)
        assert eb["yerr"] == pytest.approx([0.4])
        assert eb["yerr_low"] == [None]

        lay = json.loads(fig.layout_json())["axes"][0]
        y_lo, y_hi = lay["y_bounds"]
        assert y_lo > 0.35, (
            f"NaN lower arm must not expand y_bounds downward: {(y_lo, y_hi)}"
        )
        assert y_hi >= 0.9 - 1e-6, (
            f"Upper arm 0.5+0.4=0.9 must expand y_bounds upward: {(y_lo, y_hi)}"
        )

        pb = lay["plot_box"]
        # Pixel y coordinate corresponding to data y=0.5 (SVG y grows downward)
        frac_05 = (0.5 - y_lo) / (y_hi - y_lo)
        px_y_05 = pb["y"] + pb["height"] * (1.0 - frac_05)

        svg = fig.to_svg()
        red_lines = re.findall(
            r'<line[^>]*x1="([^"]+)"[^>]*y1="([^"]+)"[^>]*x2="([^"]+)"[^>]*y2="([^"]+)"[^>]*stroke="#cc0000"',
            svg,
            re.IGNORECASE,
        )
        assert len(red_lines) >= 1, "Expected upper red error bar in SVG"
        for _x1, y1, _x2, y2 in red_lines:
            assert max(float(y1), float(y2)) <= px_y_05 + 1.5, (
                f"Unexpected lower error arm below y=0.5 (px {px_y_05:.2f}): y1={y1}, y2={y2}"
            )

    def test_errorbar_fmt_none_suppresses_explicit_linestyle_and_marker(self) -> None:
        fig, ax = plt.subplots()
        ax.errorbar(
            [0.0, 1.0],
            [0.5, 0.8],
            yerr=0.1,
            fmt="none",
            ls="--",
            marker="o",
            ecolor="#008844",
        )

        series = json.loads(fig.to_json())["axes"][0]["series"]
        assert len(series) == 1
        assert "ErrorBar" in series[0]
        assert series[0]["ErrorBar"]["linewidth"] == pytest.approx(0.0)
        assert series[0]["ErrorBar"]["marker"] == "None"
        assert "<svg" in fig.to_svg()


class TestCustomDashAndCapstyle:
    """`plot(..., ls=(0, (4, 2)), dashes=(4, 2), solid_capstyle='round')` in SVG."""

    def test_custom_dash_tuple_dashes_and_capstyle(self) -> None:
        x = np.linspace(0.0, 10.0, 20)

        fig, ax = plt.subplots()
        ax.plot(x, np.sin(x), ls=(0, (4, 2)), color="#1122aa")
        ax.plot(x, np.cos(x), dashes=(6, 3, 1, 3), color="#aa2211")
        ax.plot(
            x,
            0.5 * np.sin(x),
            color="#228833",
            linewidth=3.0,
            solid_capstyle="round",
        )

        svg = fig.to_svg()
        assert "stroke-dasharray=" in svg
        assert re.search(r'stroke-dasharray="4(?:\.0+)?,\s*2(?:\.0+)?"', svg)
        assert re.search(
            r'stroke-dasharray="6(?:\.0+)?,\s*3(?:\.0+)?,\s*1(?:\.0+)?,\s*3(?:\.0+)?"',
            svg,
        )
        assert 'stroke-linecap="round"' in svg

    def test_odd_dash_pattern_renders_dashed_across_svg_pdf_and_cpu_png(
        self, tmp_path: Path
    ) -> None:
        x = np.linspace(0.0, 10.0, 40)
        y = np.full_like(x, 0.5)

        fig_dash, ax_d = plt.subplots(figsize=(4.0, 2.0))
        ax_d.plot(x, y, ls=(0, (4, 2, 1)), color="#cc0000", linewidth=3.0)
        ax_d.format(
            xlim=(0, 10), ylim=(0, 1), spines="none", xticks=[], yticks=[], grid=False
        )

        fig_solid, ax_s = plt.subplots(figsize=(4.0, 2.0))
        ax_s.plot(x, y, ls="-", color="#cc0000", linewidth=3.0)
        ax_s.format(
            xlim=(0, 10), ylim=(0, 1), spines="none", xticks=[], yticks=[], grid=False
        )

        svg_dash = fig_dash.to_svg()
        assert "stroke-dasharray=" in svg_dash

        pdf_dash = fig_dash.to_pdf(compress=False)
        assert pdf_dash.startswith(b"%PDF-")
        assert (
            b"[4 2 1 4 2 1]0 d" in pdf_dash
            or b"] 0 d" in pdf_dash
            or b"]0 d" in pdf_dash
        )

        p_dash = tmp_path / "odd_dash.png"
        p_solid = tmp_path / "solid.png"
        fig_dash.save(p_dash, dpi=120, backend="cpu")
        fig_solid.save(p_solid, dpi=120, backend="cpu")
        arr_dash = np.asarray(Image.open(p_dash).convert("RGBA"))
        arr_solid = np.asarray(Image.open(p_solid).convert("RGBA"))

        red_dash = int(
            np.count_nonzero((arr_dash[:, :, 0] > 150) & (arr_dash[:, :, 1] < 80))
        )
        red_solid = int(
            np.count_nonzero((arr_solid[:, :, 0] > 150) & (arr_solid[:, :, 1] < 80))
        )
        assert red_dash > 20
        assert red_dash < red_solid * 0.88, (
            f"Expected odd-dash line to have visible gaps vs solid ({red_dash} vs {red_solid})"
        )


class TestFillBetweenInterpolate:
    """`fill_between(..., where=..., interpolate=True)` inserts exact linear crossing point."""

    def test_fill_between_interpolate_inserts_exact_crossing(self) -> None:
        x = np.array([0.0, 1.0, 2.0, 3.0])
        y1 = np.array([-1.0, 1.0, 1.0, -1.0])
        y2 = np.array([0.0, 0.0, 0.0, 0.0])

        fig_interp, ax_interp = plt.subplots()
        ax_interp.fill_between(
            x, y1, y2, where=(y1 > y2), interpolate=True, color="#2266cc"
        )

        fig_raw, ax_raw = plt.subplots()
        ax_raw.fill_between(
            x, y1, y2, where=(y1 > y2), interpolate=False, color="#2266cc"
        )

        fb_interp = json.loads(fig_interp.to_json())["axes"][0]["series"][0][
            "FillBetween"
        ]
        fb_raw = json.loads(fig_raw.to_json())["axes"][0]["series"][0]["FillBetween"]

        assert fb_raw["x"] == pytest.approx([1.0, 2.0])
        assert fb_interp["x"] == pytest.approx([0.5, 1.0, 2.0, 2.5])
        assert fb_interp["y1"] == pytest.approx([0.0, 1.0, 1.0, 0.0])
        assert fb_interp["y2"] == pytest.approx([0.0, 0.0, 0.0, 0.0])
        assert "<svg" in fig_interp.to_svg()

    def test_fill_between_interpolate_multiple_islands_share_single_cycle_color(
        self,
    ) -> None:
        x = np.linspace(0.0, 4.0 * np.pi, 100)
        y1 = np.sin(x)
        y2 = np.zeros_like(x)

        fig, ax = plt.subplots()
        ax.fill_between(x, y1, y2, where=(y1 > y2), interpolate=True)

        series = json.loads(fig.to_json())["axes"][0]["series"]
        fb_series = [s["FillBetween"] for s in series if "FillBetween" in s]
        assert len(fb_series) >= 2
        colors = {json.dumps(fb["color"], sort_keys=True) for fb in fb_series}
        assert len(colors) == 1, (
            f"Expected identical color across all islands, got {colors}"
        )


class TestContourLinestyles:
    """`contour(..., linestyles=['-', '--'])` renders dashed contour lines in SVG."""

    def test_contour_explicit_linestyles_render_dashed_in_svg(self) -> None:
        x = np.linspace(-2.0, 2.0, 25)
        y = np.linspace(-2.0, 2.0, 25)
        xx, yy = np.meshgrid(x, y)
        z = np.exp(-(xx**2 + yy**2))

        fig, ax = plt.subplots()
        ax.contour(
            x,
            y,
            z,
            levels=[0.2, 0.5, 0.8],
            linestyles=["-", "--", ":"],
            colors="#111111",
        )

        svg = fig.to_svg()
        assert "stroke-dasharray=" in svg


class TestTypographyAndGridOverrides:
    """`titleweight`, `suptitleweight`, `suptitlesize`, `abcsize`, `abccolor`, `titlecolor`, `labelpad`, `rc['grid.linestyle']`."""

    def test_axes_and_figure_typography_overrides(self) -> None:
        fig, axs = plt.subplots(1, 2)
        for ax in axs:
            ax.plot([0, 1, 2], [0, 2, 1])

        fig.format(
            suptitle="Main SupTitle",
            suptitleweight="normal",
            suptitlesize=15.0,
            abc="a.",
            abcsize=13.0,
            abccolor="#aa1122",
        )
        axs[0].format(
            title="Panel Zero",
            titleweight="bold",
            titlecolor="#1133aa",
            xlabel="X Axis",
            ylabel="Y Axis",
            labelpad=10.0,
        )
        axs[1].format(title="Panel One", titleweight="normal")

        svg = fig.to_svg()
        assert "Main SupTitle" in svg
        assert "Panel Zero" in svg
        assert "#1133aa" in svg.lower()
        assert "#aa1122" in svg.lower()
        assert 'font-size="15.00"' in svg or 'font-size="15"' in svg
        assert 'font-size="13.00"' in svg or 'font-size="13"' in svg
        assert 'font-weight="bold"' in svg

        # Verify labelpad shifts xlabel farther from axes compared to smaller pad
        fig_small, ax_small = plt.subplots(figsize=(3.5, 2.5))
        ax_small.plot([0, 1], [0, 1])
        ax_small.format(xlabel="PadTest", labelpad=2.0)
        lay_small = json.loads(fig_small.layout_json())["axes"][0]

        fig_big, ax_big = plt.subplots(figsize=(3.5, 2.5))
        ax_big.plot([0, 1], [0, 1])
        ax_big.format(xlabel="PadTest", labelpad=18.0)
        lay_big = json.loads(fig_big.layout_json())["axes"][0]

        dist_small = lay_small["xlabel"]["y"] - (
            lay_small["plot_box"]["y"] + lay_small["plot_box"]["height"]
        )
        dist_big = lay_big["xlabel"]["y"] - (
            lay_big["plot_box"]["y"] + lay_big["plot_box"]["height"]
        )
        assert dist_big > dist_small + 8.0

    def test_rc_grid_linestyle_dashed_renders_in_svg(self) -> None:
        with plt.rc.context({"grid.linestyle": "--", "grid": True}):
            fig, ax = plt.subplots()
            ax.plot([0, 1, 2], [0, 1, 0])
            svg = fig.to_svg()
            assert "stroke-dasharray=" in svg

    def test_axis_proxy_grid_and_spine_set_linewidth(self) -> None:
        fig, ax = plt.subplots()
        ax.plot([0, 1, 2], [0, 2, 1])
        ax.xaxis.grid(True, ls="--", color="#cc0000", lw=0.8)
        ax.spines["left"].set_linewidth(2.5)

        cfg = json.loads(fig.to_json())["axes"][0]["config"]
        assert cfg["spine_lw_left"] == pytest.approx(2.5)
        assert cfg["spine_lw_bottom"] is None
        assert cfg["spine_lw_top"] is None
        assert cfg["spine_lw_right"] is None

        svg = fig.to_svg()
        # Only the single left spine should have stroke-width="2.50"
        thick_lines = re.findall(r'<line[^>]*stroke-width="2\.50?"', svg)
        assert len(thick_lines) == 1, (
            f"Expected only left spine at lw=2.50, found {len(thick_lines)}"
        )

        # Vertical (X) gridlines are dashed #cc0000; horizontal (Y) gridlines must NOT inherit #cc0000 or dashes
        red_grid_lines = re.findall(
            r'<line[^>]*x1="([^"]+)"[^>]*y1="([^"]+)"[^>]*x2="([^"]+)"[^>]*y2="([^"]+)"[^>]*stroke="#cc0000"[^>]*stroke-dasharray=',
            svg,
            re.IGNORECASE,
        )
        assert len(red_grid_lines) >= 1, "Expected dashed red X gridlines"
        for x1, y1, x2, y2 in red_grid_lines:
            assert float(x1) == pytest.approx(float(x2), abs=0.05), (
                f"Red dashed gridline leaked onto horizontal Y gridline: {(x1, y1, x2, y2)}"
            )


class TestSpanningLabelsAndWspace:
    """`axs.format(xlabel=...)` spanning & explicit `wspace` gap check."""

    @pytest.mark.parametrize("share", [0, False, "none"])
    def test_unshared_labels_stay_on_each_axes_by_default(self, share: object) -> None:
        fig, axs = plt.subplots(2, 2, share=share)
        axs.set_xlabel("Time")
        axs.set_ylabel("Amplitude")
        axs[0].set_xlabel("Distance")
        layout = json.loads(fig.layout_json())
        assert not layout["span_labels"]
        assert [ax["xlabel"]["text"] for ax in layout["axes"]] == [
            "Distance",
            "Time",
            "Time",
            "Time",
        ]
        assert all(ax["ylabel"]["text"] == "Amplitude" for ax in layout["axes"])

    def test_shared_axes_keep_outer_labels_when_span_is_off(self) -> None:
        fig, axs = plt.subplots(2, 2, share=3)
        axs[0, 0].format(xlabel="Inner X", ylabel="Outer Y")
        axs[0, 1].format(ylabel="Inner Y")
        axs[1, 0].format(xlabel="Outer X")
        layout = json.loads(fig.layout_json())
        assert not layout["span_labels"]
        assert layout["axes"][0]["ylabel"]["text"] == "Outer Y"
        assert layout["axes"][2]["xlabel"]["text"] == "Outer X"
        assert layout["axes"][0]["xlabel"] is None
        assert layout["axes"][1]["ylabel"] is None

    def test_explicit_span_overrides_global_and_axis_defaults(self) -> None:
        with plt.rc.context(span=True):
            fig, axs = plt.subplots(2, 2, share=False, spany=False)
            axs.format(xlabel="Time", ylabel="Amplitude")
            layout = json.loads(fig.layout_json())
            assert [label["text"] for label in layout["span_labels"]] == ["Time"]
            assert all(ax["ylabel"]["text"] == "Amplitude" for ax in layout["axes"])
            fig = plt.figure(share=False, span=False)
            axs = fig.subplots(2, 2)
            axs.format(xlabel="Time", ylabel="Amplitude")
            assert json.loads(fig.layout_json())["span_labels"] == []

    def test_mercator_and_cartesian_inset_grid(self) -> None:
        fig, axs = plt.subplots(ncols=2, share=0, proj=["merc", "cart"])
        insets = axs.inset([0.65, 0.65, 0.33, 0.33], zoom=False)
        image = np.arange(100).reshape(10, 10)
        insets.imshow(image)
        axs.format(xlabel="Time")
        layout = json.loads(fig.layout_json())
        assert not layout["span_labels"]
        left, right = layout["axes"]
        assert left["xlabel"]["text"] == right["xlabel"]["text"] == "Time"
        assert left["plot_box"]["width"] == pytest.approx(
            right["plot_box"]["width"], rel=0.01
        )
        insets[0].imshow(image, extent=(-20, 20, -40, 40))
        axes = json.loads(fig.to_json())["axes"]
        geo, cart = [a["insets"][0]["axes"]["series"] for a in axes]
        assert geo[0]["Image"]["extent"] is None
        assert geo[1]["Image"]["extent"] == [-20, 20, -40, 40]
        assert cart[0]["Image"]["extent"] == [-0.5, 9.5, 9.5, -0.5]

    @pytest.mark.parametrize("share", ["auto", False])
    def test_axs_format_xlabel_spans_cleanly_across_bottom_row(
        self, share: object
    ) -> None:
        fig, axs = plt.subplots(1, 2, share=share, span=True)
        axs[0].plot([0, 1], [0, 1])
        axs[1].plot([0, 1], [1, 0])
        axs.format(xlabel="Shared X")

        lay = json.loads(fig.layout_json())
        span_texts = [s["text"] for s in lay["span_labels"]]
        assert span_texts == ["Shared X"]
        assert lay["axes"][0]["xlabel"] is None
        assert lay["axes"][1]["xlabel"] is None

        svg = fig.to_svg()
        assert svg.count("Shared X") == 1

    def test_axs_format_ylabel_spans_cleanly_across_left_col_when_unshared(
        self,
    ) -> None:
        fig, axs = plt.subplots(2, 1, share=False, span=True)
        axs[0].plot([0, 1], [0, 1])
        axs[1].plot([0, 1], [0, 10])
        axs.format(ylabel="Shared Y")

        lay = json.loads(fig.layout_json())
        span_texts = [s["text"] for s in lay["span_labels"]]
        assert span_texts == ["Shared Y"]
        assert lay["axes"][0]["ylabel"] is None
        assert lay["axes"][1]["ylabel"] is None

    def test_unshared_2x2_span_labels_deduplicated_in_svg(self) -> None:
        fig, axs = plt.subplots(2, 2, share=False, span=True)
        for ax in axs:
            ax.plot([0, 1], [0, 1])
        axs.format(xlabel="Shared X", ylabel="Shared Y")

        lay = json.loads(fig.layout_json())
        span_texts = [s["text"] for s in lay["span_labels"]]
        assert "Shared X" in span_texts
        assert "Shared Y" in span_texts
        for ax_lay in lay["axes"]:
            assert ax_lay["xlabel"] is None
            assert ax_lay["ylabel"] is None

        svg = fig.to_svg()
        assert svg.count("Shared X") == 1
        assert svg.count("Shared Y") == 1

    def test_wspace_explicit_gap(self) -> None:
        fig_narrow, axs_n = plt.subplots(1, 2, wspace="4pt")
        axs_n.plot([0, 1], [0, 1])
        lay_n = json.loads(fig_narrow.layout_json())["axes"]
        gap_n = lay_n[1]["plot_box"]["x"] - (
            lay_n[0]["plot_box"]["x"] + lay_n[0]["plot_box"]["width"]
        )

        fig_wide, axs_w = plt.subplots(1, 2, wspace="28pt")
        axs_w.plot([0, 1], [0, 1])
        lay_w = json.loads(fig_wide.layout_json())["axes"]
        gap_w = lay_w[1]["plot_box"]["x"] - (
            lay_w[0]["plot_box"]["x"] + lay_w[0]["plot_box"]["width"]
        )
        assert gap_w > gap_n + 15.0


class TestSavefigTightBbox:
    """`savefig(..., bbox_inches='tight', pad_inches=...)` adjusts padding and restores spec."""

    def test_savefig_bbox_inches_tight_pad_inches_and_restore(
        self, tmp_path: Path
    ) -> None:
        fig, ax = plt.subplots()
        ax.plot([0, 1, 2], [0, 2, 1])
        ax.format(xlabel="X", ylabel="Y")

        spec_before = fig.to_json()
        p_tight = tmp_path / "tight.svg"
        p_loose = tmp_path / "loose.svg"

        fig.savefig(p_tight, bbox_inches="tight", pad_inches=0.05)
        fig.savefig(p_loose, bbox_inches="tight", pad_inches=0.5)

        # Original spec pads must be restored cleanly after savefig()
        assert fig.to_json() == spec_before

        w_tight, h_tight = _extract_svg_viewbox_wh(p_tight.read_text(encoding="utf-8"))
        w_loose, h_loose = _extract_svg_viewbox_wh(p_loose.read_text(encoding="utf-8"))
        assert w_loose > w_tight + 40.0
        assert h_loose > h_tight + 40.0

    def test_savefig_tight_restores_pads_on_error(self, tmp_path: Path) -> None:
        fig, ax = plt.subplots()
        ax.plot([0, 1, 2], [0, 2, 1])
        spec_before = fig.to_json()

        with pytest.raises((ValueError, RuntimeError)):
            fig.save(
                tmp_path / "fail.svg",
                bbox_inches="tight",
                pad_inches=0.5,
                facecolor="not-a-color",
            )

        assert fig.to_json() == spec_before


class TestLegendAnchorAndSpacing:
    """`ax.legend(bbox_to_anchor=...)` and `fig.legend(columnspacing=..., pad=...)`."""

    def test_axes_legend_bbox_to_anchor(self) -> None:
        fig, ax = plt.subplots(figsize=(4.5, 3.0))
        ax.plot([0, 1], [0, 1], label="Alpha")
        ax.plot([0, 1], [1, 0], label="Beta")
        ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0))

        spec = json.loads(fig.to_json())
        leg_guides = [g["Legend"] for g in spec["guides"] if "Legend" in g]
        assert len(leg_guides) == 1
        assert leg_guides[0]["bbox_to_anchor"] == pytest.approx([1.02, 1.0])

        lay = json.loads(fig.layout_json())
        pb = lay["axes"][0]["plot_box"]
        # Legend anchored at x=1.02 must be positioned to the right of plot_box right edge
        # AND stay completely inside the figure canvas (not clipped at right edge)
        leg_lay = lay["legends"][0]
        box = leg_lay["box_rect"]
        assert box["x"] >= pb["x"] + pb["width"] - 1.0
        assert box["x"] + box["width"] <= lay["figure_width_pt"] + 1e-6
        assert "<svg" in fig.to_svg()

    def test_axes_legend_bbox_to_anchor_4tuple_vs_2tuple(self) -> None:
        fig_4, ax_4 = plt.subplots(figsize=(4.5, 3.0))
        ax_4.plot([0, 1], [0, 1], label="S1")
        ax_4.legend(loc="upper right", bbox_to_anchor=(0.0, 0.0, 0.5, 0.5))

        fig_2, ax_2 = plt.subplots(figsize=(4.5, 3.0))
        ax_2.plot([0, 1], [0, 1], label="S1")
        ax_2.legend(loc="upper right", bbox_to_anchor=(0.0, 0.0))

        spec_4 = json.loads(fig_4.to_json())
        leg_4_spec = next(g["Legend"] for g in spec_4["guides"] if "Legend" in g)
        assert leg_4_spec["bbox_to_anchor"] == pytest.approx([0.0, 0.0])
        assert leg_4_spec["bbox_to_anchor_size"] == pytest.approx([0.5, 0.5])

        lay_4 = json.loads(fig_4.layout_json())
        lay_2 = json.loads(fig_2.layout_json())
        pb_4 = lay_4["axes"][0]["plot_box"]
        box_4 = lay_4["legends"][0]["box_rect"]
        box_2 = lay_2["legends"][0]["box_rect"]

        # With (0, 0, 0.5, 0.5) and loc="upper right", right edge aligns to x=0.5 of axes
        assert box_4["x"] + box_4["width"] == pytest.approx(
            pb_4["x"] + 0.5 * pb_4["width"], abs=2.0
        )
        assert box_4["x"] > box_2["x"] + 10.0
        assert "<svg" in fig_4.to_svg()

    def test_figure_legend_columnspacing_and_pad(self) -> None:
        fig_narrow, axs_n = plt.subplots(1, 2)
        axs_n[0].plot([0, 1], [0, 1], label="One")
        axs_n[1].plot([0, 1], [1, 0], label="Two")
        fig_narrow.legend(loc="b", ncols=2, columnspacing=0.5, pad=0.4)

        fig_wide, axs_w = plt.subplots(1, 2)
        axs_w[0].plot([0, 1], [0, 1], label="One")
        axs_w[1].plot([0, 1], [1, 0], label="Two")
        fig_wide.legend(loc="b", ncols=2, columnspacing=4.0, pad=2.5)

        lay_n = json.loads(fig_narrow.layout_json())
        lay_w = json.loads(fig_wide.layout_json())
        assert (
            lay_w["legends"][0]["box_rect"]["width"]
            > lay_n["legends"][0]["box_rect"]["width"] + 10.0
        )
        assert "<svg" in fig_wide.to_svg()


class TestTextBboxBoxstyle:
    """`text(..., bbox={'boxstyle': 'round,pad=...', 'lw': ...})` and `'square,pad=...'`."""

    def test_text_bbox_round_and_square_boxstyles(self) -> None:
        fig, ax = plt.subplots()
        ax.plot([0, 2], [0, 2])
        ax.text(
            0.5,
            1.5,
            "RoundBox",
            fontsize=10.0,
            bbox={
                "boxstyle": "round,pad=0.3",
                "fc": "#ffffff",
                "ec": "#112233",
                "lw": 1.5,
            },
        )
        ax.text(
            1.5,
            0.5,
            "SquareBox",
            fontsize=10.0,
            bbox={
                "boxstyle": "square,pad=0.2",
                "fc": "#ffeeee",
                "ec": "#445566",
                "lw": 0.75,
            },
        )

        spec = json.loads(fig.to_json())
        anns = spec["axes"][0]["annotations"]
        round_ann = next(a for a in anns if a["text"] == "RoundBox")
        square_ann = next(a for a in anns if a["text"] == "SquareBox")

        assert round_ann["bbox_pad"] == pytest.approx(3.0)
        assert round_ann["bbox_radius_pt"] == pytest.approx(2.5)
        assert round_ann["bbox_linewidth"] == pytest.approx(1.5)

        assert square_ann["bbox_pad"] == pytest.approx(2.0)
        assert square_ann["bbox_radius_pt"] == pytest.approx(0.0)
        assert square_ann["bbox_linewidth"] == pytest.approx(0.75)

        svg = fig.to_svg()
        assert 'rx="2.50"' in svg or 'rx="2.5"' in svg
        assert 'stroke-width="1.50"' in svg or 'stroke-width="1.5"' in svg
        assert "#112233" in svg.lower()
        assert "#445566" in svg.lower()


class TestMathtextAngleBracketsAndFloorCeil:
    """Mathtext `\\langle`, `\\rangle`, `\\lfloor`, `\\rfloor`, `\\lceil`, `\\rceil` render in SVG."""

    def test_mathtext_langle_rangle_floor_ceil(self) -> None:
        fig, ax = plt.subplots()
        ax.plot([0, 1], [0, 1])
        ax.format(
            xlabel=r"$\langle x \rangle$",
            ylabel=r"$\lfloor y \rfloor + \lceil z \rceil$",
        )
        svg = fig.to_svg()
        assert "⟨" in svg
        assert "⟩" in svg
        assert "⌊" in svg
        assert "⌋" in svg
        assert "⌈" in svg
        assert "⌉" in svg


class TestAxhlineOverPcolormeshZorder:
    """`ax.pcolormesh(z); ax.axhline(0.5, color='#ff0000')` draws the red `axhline` AFTER `pcolormesh`."""

    def test_axhline_draws_above_pcolormesh_in_svg(self) -> None:
        z = np.arange(16, dtype=np.float64).reshape(4, 4)
        fig, ax = plt.subplots()
        ax.pcolormesh(z, cmap="Viridis")
        ax.axhline(1.5, color="#ff0000", linewidth=2.0)

        svg = fig.to_svg()
        # QuadMesh cells are drawn as <rect ...> or <image ...> before the red axhline <line ...>
        red_line = re.search(r'<line[^>]*stroke="#ff0000"', svg, re.IGNORECASE)
        assert red_line is not None, "Expected red axhline <line> in SVG"

        # Find the last pcolormesh cell/image element in the SVG
        mesh_matches = list(
            re.finditer(
                r'<(?:rect|image)[^>]*fill="rgb\(|<image\b|<rect[^>]*fill="#[0-9a-fA-F]{6}"',
                svg,
            )
        )
        # Filter out white background/axes frame rects; Viridis cells have non-white/non-black fills
        viridis_rects = [
            m
            for m in mesh_matches
            if not re.search(r'fill="#(?:ffffff|000000)"', m.group(0), re.IGNORECASE)
        ]
        assert viridis_rects, "Expected pcolormesh cells in SVG"
        assert red_line.start() > viridis_rects[-1].start(), (
            "Default axhline must draw AFTER pcolormesh cells in SVG"
        )

    def test_default_axhline_stays_behind_explicit_high_zorder_pcolormesh(self) -> None:
        z = np.arange(16, dtype=np.float64).reshape(4, 4)
        fig, ax = plt.subplots()
        ax.pcolormesh(z, cmap="Viridis", zorder=3)
        ax.axhline(1.5, color="#ff0000", linewidth=2.0)

        svg = fig.to_svg()
        red_line = re.search(r'<line[^>]*stroke="#ff0000"', svg, re.IGNORECASE)
        assert red_line is not None, "Expected red axhline <line> in SVG"

        mesh_matches = list(
            re.finditer(
                r'<(?:rect|image)[^>]*fill="rgb\(|<image\b|<rect[^>]*fill="#[0-9a-fA-F]{6}"',
                svg,
            )
        )
        viridis_rects = [
            m
            for m in mesh_matches
            if not re.search(r'fill="#(?:ffffff|000000)"', m.group(0), re.IGNORECASE)
        ]
        assert viridis_rects, "Expected pcolormesh cells in SVG"
        assert red_line.start() < viridis_rects[0].start(), (
            "Default axhline must stay BEHIND explicit zorder=3 pcolormesh in SVG"
        )


class TestDejaVuSansWidthEstimate:
    """DejaVu Sans text width estimate is wider than TeX Gyre Heros so labels don't overflow."""

    def test_dejavu_sans_reserves_wider_layout_than_tex_gyre_heros(self) -> None:
        from plotato._plotato import (
            estimate_text_size_heuristic_pt,
            measure_text_size_pt,
        )

        # Heuristic family scaling always distinguishes DejaVu Sans > TeX Gyre Heros.
        assert (
            estimate_text_size_heuristic_pt(
                "Perturbation Amplitude Measurement Label", 10.0, False, "DejaVu Sans"
            )[0]
            > estimate_text_size_heuristic_pt(
                "Perturbation Amplitude Measurement Label",
                10.0,
                False,
                "TeX Gyre Heros",
            )[0]
        )

        w_probe_heros = measure_text_size_pt(
            "WWWW", 10.0, False, None, "TeX Gyre Heros"
        )[0]
        w_probe_djv = measure_text_size_pt("WWWW", 10.0, False, None, "DejaVu Sans")[0]
        if w_probe_djv <= w_probe_heros:
            pytest.skip(
                "TeX Gyre Heros is not installed on this host; both families resolve to the same fallback face"
            )

        long_label = "Perturbation Amplitude Measurement Label"
        with plt.rc.context({"font.family": "TeX Gyre Heros"}):
            fig_heros, ax_heros = plt.subplots()
            ax_heros.plot([0, 1], [0, 1], label=long_label)
            ax_heros.legend(loc="r")
            lay_heros = json.loads(fig_heros.layout_json())

        with plt.rc.context({"font.family": "DejaVu Sans"}):
            fig_djv, ax_djv = plt.subplots()
            ax_djv.plot([0, 1], [0, 1], label=long_label)
            ax_djv.legend(loc="r")
            lay_djv = json.loads(fig_djv.layout_json())

        w_heros = lay_heros["legends"][0]["box_rect"]["width"]
        w_djv = lay_djv["legends"][0]["box_rect"]["width"]
        assert w_djv > w_heros
