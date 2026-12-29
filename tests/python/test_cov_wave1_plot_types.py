"""Wave 1 behavioral tests for parametric, raincloud, heatmap, circos, and hawkeye."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import plotato as plt
from plotato._extra_bio_geo_circos import _normalize_sectors, _parse_bed_record, circos
from plotato._extra_bio_geo_hawkeye import _anchor_to_bounds, curvedtext, hawkeye
from plotato._plot_types_heatmap import (
    _apply_area_df_ticks,
    _bilinear_sample,
    _interpolate_vectors_to_grid,
    _is_multi_area_data,
    _unpack_area_series,
    heatmap,
)
from plotato._plot_types_parametric import (
    _build_colorbar_kw,
    _eval_norm_array,
    _resolve_color_mapping,
    parametric,
)
from plotato._plot_types_raincloud import (
    _gaussian_kde,
    _normalize_group_arrays,
    _pick_colors,
    raincloud,
)
from plotato.norms import LogNorm
from plotato.scales import DiscreteNorm, DivergingNorm


class TestParametricRaincloudHeatmap:
    def test_color_mapping_and_parametric_modes(self) -> None:
        # _resolve_color_mapping: empty finite, robust (True, scalar, pair), symmetric, vcenter, levels, discrete, DivergingNorm
        vals = np.array([1.0, 2.0, 3.0, 10.0, 100.0])
        _, lo0, hi0, _, _, _ = _resolve_color_mapping(np.array([np.nan]))
        assert (lo0, hi0) == (0.0, 1.0)
        _, lo_r1, hi_r1, _, _, _ = _resolve_color_mapping(vals, robust=True)
        assert lo_r1 >= 1.0 and hi_r1 <= 100.0
        _, lo_r2, hi_r2, _, _, _ = _resolve_color_mapping(vals, robust=(10.0, 90.0))
        assert lo_r2 < hi_r2
        _, lo_r3, hi_r3, _, _, _ = _resolve_color_mapping(vals, robust=95.0)
        assert lo_r3 < hi_r3
        _, lo_s, hi_s, n_s, _, _ = _resolve_color_mapping(
            np.array([-2.0, 5.0]), symmetric=True, vcenter=1.0
        )
        assert (
            lo_s == pytest.approx(-3.0)
            and hi_s == pytest.approx(5.0)
            and n_s is not None
        )
        _, _, _, _, ax_div, _ = _resolve_color_mapping(
            np.array([-1.0, 3.0]), norm=DivergingNorm(vcenter=0.0, fair=True), levels=4
        )
        assert ax_div is not None
        _, _, _, _, _, lvls_d = _resolve_color_mapping(vals, discrete=True)
        assert lvls_d is not None and len(lvls_d) == 11

        # _eval_norm_array across log, diverging, twoslope, boundary, discrete, callable
        arr = np.array([1.0, 10.0, 100.0])
        assert _eval_norm_array(arr, 1.0, 100.0, LogNorm())[1] == pytest.approx(0.5)
        assert _eval_norm_array(
            np.array([-2.0, 0.0, 4.0]), -2.0, 4.0, DivergingNorm(0.0, fair=True)
        )[1] == pytest.approx(0.5)
        assert _eval_norm_array(
            np.array([-2.0, 0.0, 4.0]), -2.0, 4.0, DivergingNorm(0.0, fair=False)
        )[0] == pytest.approx(0.0)
        assert _eval_norm_array(
            arr, 1.0, 100.0, DiscreteNorm([1.0, 10.0, 100.0])
        ).shape == (3,)
        assert _eval_norm_array(
            arr, 1.0, 100.0, DiscreteNorm([1.0, 10.0, 100.0], norm="log")
        ).shape == (3,)
        assert _eval_norm_array(arr, 1.0, 100.0, lambda a: np.full_like(a, 0.3))[
            0
        ] == pytest.approx(0.3)

        cb_kw = _build_colorbar_kw(
            {"shrink": 0.8},
            label="L",
            extend="both",
            levels=[0.0, 1.0],
            discrete=True,
            norm="linear",
        )
        assert cb_kw["label"] == "L" and cb_kw["extend"] == "both"

        # parametric(): y=None, categorical c, segment-colored c (len N-1), cmap_kw, colorbar, NaN gap, errors
        fig, ax = plt.subplots()
        m1 = parametric(
            ax,
            [0.0, 1.0, 2.0, 1.5],
            cmap="viridis",
            cmap_kw={"left": 0.1},
            colorbar="r",
            label="arc",
        )
        assert m1 is not None
        m2 = parametric(
            ax,
            [0.0, 1.0, 2.0, 3.0],
            [0.0, 1.0, np.nan, 2.0],
            c=["A", "B", "C", "D"],
            cmap="plasma",
            cbar=True,
        )
        assert m2 is not None
        m3 = parametric(
            ax,
            [0.0, 1.0, 2.0, 3.0],
            [1.0, 0.5, 1.5, 2.0],
            c=[0.2, 0.5, 0.8],
            levels=[0.0, 0.5, 1.0],
        )
        assert m3 is not None
        assert "<svg" in fig.to_svg()

        with pytest.raises(ValueError):
            parametric(ax, [0.0, 1.0], [0.0])
        with pytest.raises(ValueError):
            parametric(ax, [0.0], [0.0])
        with pytest.raises(ValueError):
            parametric(ax, [0.0, 1.0, 2.0], [0.0, 1.0, 2.0], c=[1.0])

    def test_raincloud_and_heatmap_helpers(self) -> None:
        assert _pick_colors(0) == []
        assert len(_pick_colors(3, cmap="viridis")) == 3
        grid = np.linspace(0.0, 10.0, 20)
        assert np.all(_gaussian_kde(np.array([]), grid) == 0.0)
        assert np.max(_gaussian_kde(np.array([5.0]), grid, bandwidth=0.5)) > 0.0
        assert (
            np.max(
                _gaussian_kde(np.array([3.0, 3.0, 3.0]), np.linspace(2.99, 3.01, 11))
            )
            > 0.0
        )
        assert len(_normalize_group_arrays(np.ones((5, 2)))) == 2
        assert len(_normalize_group_arrays(np.array([1.0, 2.0, 3.0]))) == 1

        rng = np.random.default_rng(1)
        data_dict = {"G1": rng.normal(0.0, 1.0, 30), "G2": rng.normal(2.0, 0.8, 30)}
        fig_v, ax_v = plt.subplots()
        raincloud(ax_v, data_dict, orientation="vertical", seed=1)
        assert "G1" in fig_v.to_svg()

        fig_h, ax_h = plt.subplots()
        raincloud(
            ax_h,
            [rng.normal(0.0, 1.0, 25), np.array([np.nan])],
            labels=["A", "Empty"],
            orientation="horizontal",
        )
        assert "A" in fig_h.to_svg()

        with pytest.raises(ValueError):
            raincloud(ax_v, data_dict, positions=[0.0])

        # Heatmap with DataFrame, origin='upper', annot, colorbar, NaN cell, error on 1D
        df = pd.DataFrame(
            [[1.0, -0.5], [np.nan, 0.8]], index=["R1", "R2"], columns=["C1", "C2"]
        )
        fig_hm, ax_hm = plt.subplots()
        m_hm = heatmap(
            ax_hm,
            df,
            cmap="coolwarm",
            origin="upper",
            fmt=".1f",
            colorbar="r",
            cbar_label="Val",
            symmetric=True,
        )
        assert m_hm is not None
        svg_hm = fig_hm.to_svg()
        assert "C1" in svg_hm and "R1" in svg_hm and "Val" in svg_hm
        with pytest.raises(ValueError):
            heatmap(ax_hm, np.array([1.0, 2.0, 3.0]))

        # Vector grid interpolation, bilinear sample, area unpacking helpers
        gx, gy, gu, gv = _interpolate_vectors_to_grid(
            np.array([0.0, 1.0, 0.0, 1.0]),
            np.array([0.0, 0.0, 1.0, 1.0]),
            np.array([1.0, 1.0, 1.0, 1.0]),
            np.array([0.0, 0.0, 0.0, 0.0]),
            grid_n=5,
        )
        assert gx.shape == (5, 5) and np.allclose(gu, 1.0)
        xg = np.array([0.0, 1.0, 2.0])
        yg = np.array([0.0, 1.0, 2.0])
        field = np.array([[0.0, 1.0, 2.0], [1.0, 2.0, 3.0], [2.0, 3.0, np.nan]])
        assert _bilinear_sample(xg, yg, field, 0.5, 0.5) == pytest.approx(1.0)
        assert np.isnan(_bilinear_sample(xg, yg, field, -1.0, 0.5))
        assert np.isnan(_bilinear_sample(xg, yg, field, 1.5, 1.5))

        df_a = pd.DataFrame(
            {"S1": [1.0, 2.0, 3.0], "S2": [2.0, 3.0, 4.0]}, index=["a", "b", "c"]
        )
        assert _is_multi_area_data(df_a) is True
        assert _is_multi_area_data(np.ones((3, 2))) is True
        sl, lb = _unpack_area_series(3, df_a, None)
        assert len(sl) == 2 and lb == ["S1", "S2"]
        sl_s, lb_s = _unpack_area_series(
            3, pd.Series([1.0, 2.0, 3.0], name="ser"), None
        )
        assert len(sl_s) == 1 and lb_s == ["ser"]
        sl_m, lb_m = _unpack_area_series(3, {"K1": [1.0, 2.0, 3.0]}, None)
        assert len(sl_m) == 1 and lb_m == ["K1"]
        sl_2d, _ = _unpack_area_series(3, np.ones((2, 3)), ["A", "B"])
        assert len(sl_2d) == 2
        sl_2d_t, _ = _unpack_area_series(3, np.ones((3, 2)), "OnlyFirst")
        assert len(sl_2d_t) == 2
        _apply_area_df_ticks(ax_hm, df_a, 3, horizontal=True)
        _apply_area_df_ticks(ax_hm, df_a, 3, horizontal=False)


class TestCircosAndHawkeye:
    def test_circos_all_track_types_and_links(self) -> None:
        assert _normalize_sectors([{"name": "c1", "size": 100.0}, ("c2", 50.0)]) == [
            ("c1", 100.0),
            ("c2", 50.0),
        ]
        assert _parse_bed_record(
            {"chrom": "c1", "start": 10, "end": 20, "color": "#ff0000"}
        ) == (
            "c1",
            10.0,
            20.0,
            "",
            1.0,
            "#ff0000",
        )
        assert _parse_bed_record(("c1", 10, 20, "g1", 5.0, "#00ff00")) == (
            "c1",
            10.0,
            20.0,
            "g1",
            5.0,
            "#00ff00",
        )

        sectors = {"chr1": 100.0, "chr2": 80.0, "chr3": 60.0}
        tracks = [
            {
                "type": "bed",
                "data": [
                    ("chr1", 10, 30, "geneA", 1.0, "#e11d48"),
                    {"chrom": "chr2", "start": 20, "end": 20},
                ],
            },
            {
                "type": "heatmap",
                "cmap": "viridis",
                "data": {"chr1": [0.1, 0.5, 0.9], "chr2": [0.2, np.nan, 0.8]},
            },
            {"type": "bar", "data": {"chr1": [0.2, 0.6, 1.0], "chr3": [0.5, 0.8]}},
            {
                "type": "scatter",
                "data": {"chr1": ([10.0, 50.0, 90.0], [0.2, 0.8, 0.5])},
                "s": 12.0,
            },
            {"type": "line", "data": {"chr2": [0.1, 0.4, 0.9, 0.3]}, "lw": 1.2},
        ]
        links = [
            ("chr1", 10.0, 30.0, "chr2", 20.0, 40.0, "#2563eb", 0.5),
            ("chr1", 60.0, "chr3", 30.0, "#16a34a", 0.6),
            {
                "source": "chr2",
                "target": "chr3",
                "start1": 50.0,
                "end1": 65.0,
                "start2": 10.0,
                "end2": 25.0,
            },
        ]
        fig, ax = plt.subplots()
        circos(ax, sectors, tracks=tracks, links=links, gap_deg=4.0)
        svg = fig.to_svg()
        assert "chr1" in svg and "chr2" in svg and "chr3" in svg

        # Empty/zero-length early return
        fig_e, ax_e = plt.subplots()
        assert circos(ax_e, {}) is ax_e
        assert circos(ax_e, {"c1": 0.0}) is ax_e

    def test_hawkeye_and_curvedtext(self) -> None:
        for anc in ("ur", "ul", "ll", "lr", "uc", "lc", "fallback", (0.1, 0.2)):
            b = _anchor_to_bounds(anc, (0.2, 0.25))
            assert len(b) == 4

        fig, ax = plt.subplots()
        ax.scatter([0.0, 10.0], [40.0, 50.0])
        # 4-tuple box & circle targets
        ins1 = hawkeye(ax, (-10.0, 20.0, 35.0, 55.0), proj="ortho", target="box")
        ins2 = hawkeye(
            ax,
            (-10.0, 20.0, 35.0, 55.0),
            proj="robin",
            target="circle",
            bounds=[0.65, 0.05, 0.3, 0.25],
        )
        # 2-tuple point mode with circle shape, target circle & box, connector, overview_extent
        ins3 = hawkeye(
            ax,
            (5.0, 45.0),
            proj="pcarree",
            anchor="ul",
            shape="circle",
            target="circle",
            connector=True,
            overview_extent=(-30, 40, 20, 70),
        )
        ins4 = hawkeye(
            ax, (5.0, 45.0), proj="pcarree", anchor="lr", target="box", connector=False
        )
        assert (
            ins1 is not None
            and ins2 is not None
            and ins3 is not None
            and ins4 is not None
        )

        # curvedtext with border, offset, upright, spacing, empty, and errors
        th = np.linspace(0.2, 2.5, 40)
        curvedtext(
            ax, np.cos(th), np.sin(th), "Ridge", offset=0.05, border=True, spacing=0.1
        )
        assert curvedtext(ax, [0.0, 1.0], [0.0, 1.0], "") is ax
        assert "<svg" in fig.to_svg()

        with pytest.raises(ValueError):
            hawkeye(ax, (1.0, 2.0, 3.0))
        with pytest.raises(ValueError):
            hawkeye(ax, (0.0, 10.0, 0.0, 10.0), proj="bad_proj_xyz")
        with pytest.raises(ValueError):
            curvedtext(ax, [0.0, 1.0], [0.0], "hi")
        with pytest.raises(ValueError):
            curvedtext(ax, [0.0], [0.0], "hi")
