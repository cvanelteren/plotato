"""Wave 1 behavioral tests for Cycle, color conversions, and swatch demos."""

from __future__ import annotations

import numpy as np
import pytest

from plotato._colors_cmap import Colormap
from plotato._colors_convert import (
    _hcl_to_rgb,
    _hex_to_rgba,
    _normalize_color_string,
    _normalize_space,
    _rgb_to_hcl,
    _space_tuple_to_rgba,
    parse_color_rgba,
    rgba_to_hex,
    to_hex,
    to_rgb,
    to_rgba,
)
from plotato._colors_cycle import (
    Cycle,
    _extract_cycler_colors,
    _normalize_cycle_prop_list,
    get_colors,
    resolve_cycle_spec,
)
from plotato._colors_data import _CUSTOM_CYCLES
from plotato._demos_swatches import (
    _hcl_to_srgb_clamped,
    _matches_filter,
    _normalize_filter_terms,
    _resolve_cmap_for_channels,
    _resolve_cycle_obj,
    show_cmaps,
    show_cycles,
)


class TestCycleAndResolution:
    def test_cycle_constructors_multi_args_props_and_errors(self) -> None:
        assert _normalize_cycle_prop_list("dashes", (4, 2)) == [(4.0, 2.0)]
        assert _normalize_cycle_prop_list("dashes", [(4, 2), (1, 1)]) == [
            (4, 2),
            (1, 1),
        ]
        assert _normalize_cycle_prop_list("dashes", None) == [None]
        assert _normalize_cycle_prop_list("linestyle", "--") == ["--"]

        # Default black cycle & kwarg colors only
        c_def = Cycle()
        assert c_def.colors == ["#000000"]
        c_kw = Cycle(color=["#ff0000", "#00ff00"], ls=["-", "--", ":"])
        assert len(c_kw) == 6  # lcm(2, 3)
        assert c_kw.props_at(0)["color"] == "#ff0000"
        assert c_kw.get_next()["linestyle"] == "-"
        assert c_kw.get_next()["linestyle"] == "--"
        assert c_kw.by_key()["linestyle"][:3] == ["-", "--", ":"]
        assert c_kw.to_list() == c_kw.colors
        assert c_kw[:2] == c_kw.colors[:2]
        assert c_kw[0] == c_kw.color_at(0)
        assert "props=" in repr(c_kw)

        # Multi-arg merge: Cycle, Colormap, built-in cycle name, color sequence, per-arg samples
        c_base = Cycle(["#111111", "#222222"], lw=[1.0, 2.0], name="base_c")
        c_merged = Cycle(
            c_base,
            Colormap("viridis"),
            "okabe_ito",
            ["#ff0000", "#0000ff"],
            samples=[3, 2, 2, 3],
            reverse=[True, False, True, False],
        )
        assert len(c_merged.colors) >= 10
        assert "linewidth" in c_merged.by_key()

        # Trailing numeric samples shorthand + N alias + normalized float samples
        c_trail = Cycle("viridis", 4)
        assert len(c_trail) == 4
        c_n = Cycle(Colormap("plasma"), N=[0.1, 0.5, 0.9])
        assert len(c_n) == 3
        c_slice = Cycle("okabe_ito", left=0.2, right=0.8, samples=10)
        assert len(c_slice) == 10
        c_multi_samp = Cycle("viridis", "plasma", samples=1)
        assert len(c_multi_samp) == 1
        c_multi_samp4 = Cycle("viridis", "plasma", samples=4)
        assert len(c_multi_samp4) == 4

        # Matplotlib cycler compatibility
        from cycler import cycler

        mpl_cyc = cycler(color=["#112233", "#445566"]) + cycler(linestyle=["-", ":"])
        c_from_mpl = Cycle(mpl_cyc, reverse=True)
        assert c_from_mpl.colors == ["#445566", "#112233"]
        assert c_from_mpl.by_key()["linestyle"] == ["-", ":"]
        assert _extract_cycler_colors(mpl_cyc) == ["#112233", "#445566"]
        assert resolve_cycle_spec(mpl_cyc) == ["#112233", "#445566"]
        assert resolve_cycle_spec(c_trail) == c_trail.colors
        assert resolve_cycle_spec(Colormap("viridis", discrete=4)) == Colormap(
            "viridis", discrete=4
        ).colors(4)
        assert resolve_cycle_spec(None) is None

        # Custom registered cycle lookup in Cycle and resolve_cycle_spec
        try:
            _CUSTOM_CYCLES["_w1_c"] = Cycle(
                ["#abcdef", "#123456"], lw=[1.5], name="_w1_c"
            )
            assert resolve_cycle_spec("_w1_c") == ["#abcdef", "#123456"]
            c_custom = Cycle("_w1_c", samples=[3], reverse=True)
            assert len(c_custom.colors) >= 2
        finally:
            _CUSTOM_CYCLES.pop("_w1_c", None)

        # Validation errors
        with pytest.raises(ValueError):
            Cycle("viridis", samples=0)
        with pytest.raises(ValueError):
            Cycle(linestyle=[])
        with pytest.raises(ValueError):
            Cycle("viridis", "plasma", left=[0.1])
        with pytest.raises(ValueError):
            Cycle("viridis", "plasma", samples=[2])
        with pytest.raises(ValueError):
            Cycle([])
        with pytest.raises(TypeError):
            Cycle(12345)  # type: ignore[arg-type]

        # get_colors
        assert len(get_colors("viridis", samples=5, left=0.1, right=0.9)) == 5
        assert len(get_colors(c_trail)) == 4
        with pytest.raises(ValueError):
            get_colors("viridis", left=0.9, right=0.1)


class TestColorConversions:
    def test_hex_hcl_colorspaces_pairs_and_normalization(self) -> None:
        # 3, 4, 6, 8 digit hex + error
        assert _hex_to_rgba("#f0a")[0] == pytest.approx(1.0)
        assert _hex_to_rgba("#f0a8")[3] == pytest.approx(0x88 / 255.0)
        assert _hex_to_rgba("#11223344")[3] == pytest.approx(0x44 / 255.0)
        with pytest.raises(ValueError):
            _hex_to_rgba("#12345")

        assert rgba_to_hex((1.0, 0.0, 0.0, 0.5), include_alpha=True) == "#ff000080"
        assert rgba_to_hex((1.0, 0.0, 0.0, 1.0), include_alpha=True) == "#ff0000"

        # HCL round-trip + dark luminance edge case
        h, c, lum = _rgb_to_hcl(0.2, 0.6, 0.8)
        r2, g2, b2 = _hcl_to_rgb(h, c, lum)
        assert (r2, g2, b2) == pytest.approx((0.2, 0.6, 0.8), abs=0.02)
        assert _rgb_to_hcl(0.0, 0.0, 0.0) == (0.0, 0.0, 0.0)
        assert _hcl_to_rgb(0.0, 0.0, 0.0) == (0.0, 0.0, 0.0)

        # All colorspaces in _space_tuple_to_rgba / to_rgba / to_rgb / to_hex
        assert _normalize_space("hsluv") == "hsl"
        assert _normalize_space("hpluv") == "hpl"
        with pytest.raises(ValueError):
            _normalize_space("cmyk")
        with pytest.raises(ValueError):
            _space_tuple_to_rgba([0.1, 0.2], "rgb")

        for sp, tup in [
            ("rgb", (0.2, 0.4, 0.6)),
            ("hcl", (120.0, 40.0, 60.0)),
            ("hsl", (200.0, 70.0, 50.0)),
            ("hpl", (200.0, 70.0, 50.0)),
            ("hls", (200.0, 70.0, 50.0)),
            ("hsv", (200.0, 70.0, 50.0)),
        ]:
            rgba = to_rgba(tup, space=sp, alpha=0.75)
            assert len(rgba) == 4 and rgba[3] == pytest.approx(0.75)
            rgb = to_rgb(tup, space=sp)
            assert len(rgb) == 3

        assert to_hex((1.0, 0.0, 0.0), True) == "#ff0000ff"
        assert to_hex("C0", cycle=["#112233", "#445566"]) == "#112233"
        assert to_hex("#abcdef", cycle=["#112233"]) == "#abcdef"

        # 2-tuple color pair specs: (Colormap, pos), (Cycle, idx/float), (cmap_name, pos), (cycle_name, idx/float), (color, alpha)
        assert len(parse_color_rgba((Colormap("viridis"), 0.5))) == 4
        assert len(parse_color_rgba((Cycle(["#ff0000", "#0000ff"]), 1))) == 4
        assert len(parse_color_rgba((Cycle(["#ff0000", "#0000ff"]), 0.5))) == 4
        assert len(parse_color_rgba(("okabe_ito", 0))) == 4
        assert len(parse_color_rgba(("okabe_ito", 0.5))) == 4
        assert len(parse_color_rgba(("viridis", 0.5))) == 4
        assert parse_color_rgba(("none", 0.4)) == (0.0, 0.0, 0.0, 0.4)
        assert parse_color_rgba(("transparent", 0.3)) == (0.0, 0.0, 0.0, 0.3)
        assert parse_color_rgba("none") == (0.0, 0.0, 0.0, 0.0)
        assert parse_color_rgba("C1")[3] == 1.0
        assert parse_color_rgba("0.25") == (0.25, 0.25, 0.25, 1.0)

        for bad_pair in [
            ("red", True),
            ("red", float("nan")),
            (123, 0.5),
            ("totally_unknown_color_xyz", 0.5),
        ]:
            with pytest.raises(ValueError):
                parse_color_rgba(bad_pair)
        with pytest.raises(ValueError):
            parse_color_rgba((0.1, 0.2, 0.3, 0.4, 0.5))
        with pytest.raises(TypeError):
            parse_color_rgba(12345)

        # _normalize_color_string validation
        assert _normalize_color_string(np.array([1.0, 0.0, 0.0])) == "#ff0000"
        assert _normalize_color_string((1.0, 0.0, 0.0, 0.5)) == "#ff000080"
        for bad in [
            np.zeros((2, 2)),
            (0.1, 0.2),
            (1.5, 0.0, 0.0),
            (float("nan"), 0.0, 0.0),
            "unknown_color_xyz_99",
            12345,
        ]:
            with pytest.raises(ValueError):
                _normalize_color_string(bad)


class TestDemosSwatches:
    def test_swatch_helpers_show_cmaps_and_show_cycles(self) -> None:
        assert _normalize_filter_terms(None) is None
        assert "diverging" in (_normalize_filter_terms("div") or set())
        assert _matches_filter("Sequential", "Viridis", {"sequential"}, None) is True
        assert _matches_filter("Sequential", "Viridis", {"diverging"}, None) is False
        assert _matches_filter("Sequential", "Viridis", None, {"viridis"}) is False

        assert _hcl_to_srgb_clamped(0.0, 0.0, 0.0) == (0.0, 0.0, 0.0)
        r, g, b = _hcl_to_srgb_clamped(180.0, 50.0, 60.0)
        assert 0.0 <= r <= 1.0 and 0.0 <= g <= 1.0 and 0.0 <= b <= 1.0

        name1, _, rgbs1 = _resolve_cmap_for_channels(Colormap("viridis"), 16)
        assert name1 == "Viridis" and rgbs1.shape == (16, 3)
        name2, _, rgbs2 = _resolve_cmap_for_channels("viridis", 16)
        assert rgbs2.shape == (16, 3) and name2

        cyc_obj = _resolve_cycle_obj(Cycle(["#ff0000", "#0000ff"], name="c2"))
        assert cyc_obj.name == "c2"
        cyc_str = _resolve_cycle_obj("okabe_ito")
        assert len(cyc_str) >= 6

        # show_cmaps with explicit Colormap, custom sliced Colormap, include_all, N, and category filter
        with pytest.raises(ValueError):
            show_cmaps("viridis", N=0)
        with pytest.raises(ValueError):
            show_cmaps(include="nonexistent_category_xyz")

        fig_cm, axs_cm = show_cmaps(
            Colormap("viridis", left=0.1, right=0.9),
            "plasma",
            include_all=True,
            N=8,
            ncols=2,
        )
        assert len(axs_cm) == 4 and "<svg" in fig_cm.to_svg()

        fig_cat, axs_cat = show_cmaps(include=["cyclic"], ignore=["twilight"])
        assert len(axs_cat) >= 1 and "<svg" in fig_cat.to_svg()

        # show_cycles with explicit names and category filter
        fig_cy, axs_cy = show_cycles(
            "okabe_ito", Cycle(["#112233", "#445566"], name="mini")
        )
        assert len(axs_cy) == 2 and "<svg" in fig_cy.to_svg()
        fig_cy2, axs_cy2 = show_cycles(include="okabe_ito")
        assert len(axs_cy2) >= 1 and "<svg" in fig_cy2.to_svg()
