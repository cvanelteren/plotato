"""Wave 1 behavioral tests for Colormap, subclasses, ops, and color/font registry."""

from __future__ import annotations

from pathlib import Path

import matplotlib.colors as mcolors
import numpy as np
import pytest

from plotato._colors_cmap import Colormap
from plotato._colors_data import (
    _CUSTOM_CMAPS,
    _CUSTOM_COLORS,
    _CUSTOM_CYCLES,
    _CUSTOM_FONTS,
)
from plotato._colors_registry import (
    register_cmaps,
    register_colors,
    register_cycles,
    register_fonts,
)
from plotato._colors_subclasses import (
    ContinuousColormap,
    DiscreteColormap,
    _eval_segment_channel,
    _normalize_segmentdata,
)


class TestColormapCoreAndOps:
    def test_colormap_constructors_slicing_merging_and_validation(self) -> None:
        with pytest.raises(ValueError):
            Colormap()
        with pytest.raises(ValueError):
            Colormap("viridis", gamma=0.0)
        with pytest.raises(ValueError):
            Colormap("viridis", discrete=0)
        with pytest.raises(ValueError):
            Colormap("viridis", left=0.8, right=0.2)
        with pytest.raises(ValueError):
            Colormap("")
        with pytest.raises(ValueError):
            Colormap("definitely_not_a_cmap_or_color_xyz")
        with pytest.raises(ValueError):
            Colormap([])
        with pytest.raises(TypeError):
            Colormap(12345)  # type: ignore[arg-type]

        # Legacy positional Colormap(name, left, right)
        cm_pos = Colormap("viridis", 0.2, 0.8)
        assert cm_pos.left == pytest.approx(0.2) and cm_pos.right == pytest.approx(0.8)
        assert cm_pos.is_custom_or_sliced() is True

        # Multi-arg merge with per-arg options, global cut/shift/alpha/reverse
        cm_merge = Colormap(
            "Blues",
            "Reds",
            left=[0.1, 0.1],
            right=[0.9, 0.9],
            reverse=[True, False],
            cut=0.1,
            shift=30.0,
            alpha=0.8,
            name="merged_wave1",
        )
        assert cm_merge.name == "merged_wave1"
        assert cm_merge.sample_rgba(0.5)[3] == pytest.approx(0.8, abs=0.02)

        cm_merge_global = Colormap(
            "viridis", "plasma", left=0.1, right=0.9, reverse=True
        )
        assert cm_merge_global.name.endswith("_r")
        with pytest.raises(ValueError):
            Colormap("viridis", "plasma", left=0.9, right=0.1)

        # Single-color monochrome perceptual colormap
        cm_mono = Colormap("#2b5b84")
        assert cm_mono.sample_rgba(0.0) != cm_mono.sample_rgba(1.0)

        # Mapping (RGB segmentdata and HSL perceptual dict)
        cm_seg = Colormap(
            {
                "r": [(0.0, 0.0), (1.0, 1.0)],
                "g": [(0.0, 0.0), (1.0, 0.5)],
                "b": [(0.0, 0.5), (1.0, 0.0)],
            },
            name="seg_map",
        )
        assert cm_seg.sample_rgba(1.0)[0] == pytest.approx(1.0, abs=0.02)
        cm_hsl = Colormap(
            {
                "hue": (10.0, 200.0),
                "saturation": (50.0, 80.0),
                "luminance": (20.0, 80.0),
            },
            name="hsl_map",
        )
        assert cm_hsl.sample_rgba(0.0) != cm_hsl.sample_rgba(1.0)

        # Sequence of Colormaps, sequence of (pos, color) pairs, discrete listmode, callable Matplotlib cmap
        cm_seq_cmaps = Colormap(
            [Colormap("viridis"), Colormap("plasma")], name="pair_seq"
        )
        assert len(cm_seq_cmaps.to_lut(16)) == 16
        cm_pairs = Colormap([(0.0, "#000000"), (0.5, "#ff0000"), (1.0, "#ffffff")])
        assert cm_pairs.sample_rgba(0.5)[0] == pytest.approx(1.0, abs=0.05)
        cm_disc = Colormap(["#ff0000", "#00ff00", "#0000ff"], listmode="discrete")
        assert cm_disc.discrete == 3
        assert cm_disc.sample_rgba(0.1)[0] == pytest.approx(1.0)
        assert cm_disc.sample_rgba(0.9)[2] == pytest.approx(1.0)

        mpl_cm = mcolors.LinearSegmentedColormap.from_list(
            "mpl_test_cm", ["#000000", "#ffffff"]
        )
        cm_from_mpl = Colormap(mpl_cm, samples=[0.0, 0.5, 1.0])
        assert cm_from_mpl.discrete == 3
        cm_from_mpl2 = Colormap("viridis", samples=[5])
        assert cm_from_mpl2.discrete == 5

        # Under / over / bad colors + single-bin discrete _map_t + gamma + shifted_180
        cm_uob = Colormap("viridis", discrete=1, gamma=2.0)
        assert cm_uob.sample_rgba(0.2) == cm_uob.sample_rgba(0.8)
        assert cm_uob.get_bad() == (0.0, 0.0, 0.0, 0.0)
        cm_uob.set_under("#112233", alpha=0.5).set_over("#445566", alpha=0.6).set_bad(
            "#778899", alpha=0.7
        )
        assert cm_uob.get_under()[3] == pytest.approx(0.5)
        assert cm_uob.get_over()[3] == pytest.approx(0.6)
        assert cm_uob.get_bad()[3] == pytest.approx(0.7)

    def test_colormap_ops_lut_cut_shift_alpha_append_and_discrete(self) -> None:
        cm = Colormap("viridis")
        assert len(cm.colors(1)) == 1
        assert len(cm.colors(5)) == 5
        with pytest.raises(ValueError):
            cm.colors(0)

        lut1 = cm.to_lut(1)
        assert len(lut1) == 1 and len(lut1[0]) == 4
        with pytest.raises(ValueError):
            cm.to_lut(0)

        cyclic_lut = cm.to_discrete_cyclic_lut(4, n=16)
        assert len(cyclic_lut) == 16 and len(cyclic_lut[0]) == 4

        # truncate, cut (0, positive, negative, invalid), shifted (0, 90)
        assert cm.truncate(0.0, 1.0).left == 0.0
        with pytest.raises(ValueError):
            cm.truncate(0.8, 0.2)
        with pytest.raises(ValueError):
            cm.cut(0.1, left=0.8, right=0.2)
        with pytest.raises(ValueError):
            cm.cut(0.9, left=0.3, right=0.7)
        cm_cut0 = cm.cut(0.0, left=0.1, right=0.9)
        assert cm_cut0.left == pytest.approx(0.1)
        cm_cut_pos = cm.cut(0.2, name="cut_pos")
        assert cm_cut_pos.name == "cut_pos" and cm_cut_pos.cut_val == pytest.approx(0.2)
        cm_cut_neg = cm.cut(-0.3, name="cut_neg")
        assert cm_cut_neg.sample_rgba(0.45) == cm_cut_neg.sample_rgba(0.55)

        assert cm.shifted(0.0).shift == 0.0
        cm_sh = cm.shifted(90.0, name="sh90")
        assert cm_sh.name == "sh90" and cm_sh.cyclic is True

        # set_alpha (scalar, 1-element sequence, multi-stop ramp, empty error)
        c_a = cm.copy()
        with pytest.raises(ValueError):
            c_a.set_alpha([])
        c_a.set_alpha([0.4])
        assert c_a.sample_rgba(0.5)[3] == pytest.approx(0.4)
        c_a.set_alpha([0.0, 1.0])
        assert c_a.sample_rgba(0.0)[3] == pytest.approx(0.0, abs=0.02)
        assert c_a.sample_rgba(1.0)[3] == pytest.approx(1.0, abs=0.02)

        # append (empty, with ratios, invalid ratios)
        assert cm.append().name == cm.name
        merged = cm.append("plasma", ratios=[1.0, 3.0], name="vp")
        assert merged.name == "vp"
        with pytest.raises(ValueError):
            cm.append("plasma", ratios=[1.0])
        with pytest.raises(ValueError):
            cm.append("plasma", ratios=[1.0, 0.0])

        # to_discrete: explicit name, sampled RGBA values including alpha ramp, single-sample rule, and invalid counts
        disc = cm.to_discrete(4, name="d4")
        assert isinstance(disc, DiscreteColormap)
        assert disc.name == "d4" and len(disc.colors()) == 4
        assert disc.sample_rgba(0.0) == pytest.approx(
            cm.sample_rgba(0.0), abs=0.5 / 255 + 1e-6
        )
        assert disc.sample_rgba(1.0) == pytest.approx(
            cm.sample_rgba(1.0), abs=0.5 / 255 + 1e-6
        )

        cm_bw = Colormap(["#000000", "#ffffff"], name="bw_ramp").copy()
        cm_bw.set_alpha([0.2, 1.0])
        positions = [0.0, 0.25, 0.75, 1.0]
        disc_pos = cm_bw.to_discrete(positions, name="bw_nonuniform")
        assert isinstance(disc_pos, DiscreteColormap)
        assert disc_pos.name == "bw_nonuniform" and len(disc_pos.colors()) == 4
        for idx, pos in enumerate(positions):
            got = disc_pos.sample_rgba((idx + 0.5) / len(positions))
            expected = cm_bw.sample_rgba(pos)
            assert got == pytest.approx(expected, abs=0.5 / 255 + 1e-6)

        # Plotato samples a single discrete bin at midpoint t=0.5.
        disc_one = Colormap(["#000000", "#ffffff"]).to_discrete(1, name="bw_mid")
        assert disc_one.name == "bw_mid" and len(disc_one.colors()) == 1
        assert disc_one.sample_rgba(0.0) == pytest.approx(
            (0.5, 0.5, 0.5, 1.0), abs=1.0 / 255 + 1e-6
        )

        with pytest.raises(ValueError):
            cm_bw.to_discrete(0)
        with pytest.raises(ValueError):
            cm_bw.to_discrete(-2)
        with pytest.raises(ValueError):
            cm_bw.to_discrete([])


class TestColormapSubclassesAndRegistry:
    def test_continuous_and_discrete_colormap_subclasses(self) -> None:
        # Segmentdata helpers: callable, 2-col, 3-col, errors
        xs = np.linspace(0.0, 1.0, 5)
        assert np.allclose(_eval_segment_channel(lambda a: a, xs), xs)
        seg3 = [(0.0, 0.0, 0.0), (0.5, 0.5, 0.8), (1.0, 1.0, 1.0)]
        vals3 = _eval_segment_channel(seg3, xs)
        assert vals3[0] == pytest.approx(0.0) and vals3[-1] == pytest.approx(1.0)
        with pytest.raises(ValueError):
            _eval_segment_channel([0.0, 0.5, 1.0], xs)
        with pytest.raises(ValueError):
            _normalize_segmentdata({"r": seg3, "g": seg3, "z": seg3})
        with pytest.raises(ValueError):
            _normalize_segmentdata({"r": seg3, "g": seg3})

        # ContinuousColormap from segmentdata (with alpha), pairs, color list, from_list, reversed
        cc1 = ContinuousColormap(
            {
                "r": seg3,
                "g": lambda a: 1.0 - a,
                "b": [(0.0, 0.2), (1.0, 0.8)],
                "a": [(0.0, 0.5), (1.0, 1.0)],
            },
            name="cc_seg",
            N=16,
            alpha=0.9,
        )
        assert cc1.sample_rgba(0.5)[3] == pytest.approx(0.9)
        cc_rev = cc1.reversed()
        assert cc_rev.name == "cc_seg_r" and cc_rev.reverse is True

        cc_list = ContinuousColormap.from_list(["#ff0000", "#0000ff"], N=16)
        assert cc_list.name == "custom"
        cc_pairs = ContinuousColormap.from_list(
            "pair_cc", [(0.0, "#000000"), (1.0, "#ffffff")], N=16
        )
        assert cc_pairs.name == "pair_cc"
        with pytest.raises(TypeError):
            ContinuousColormap.from_list("missing_colors")
        with pytest.raises(ValueError):
            ContinuousColormap(["#000000"], N=1)
        with pytest.raises(ValueError):
            ContinuousColormap([])
        with pytest.raises(TypeError):
            ContinuousColormap(12345)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            ContinuousColormap(["#000000", "#ffffff"], left=0.8, right=0.2)

        # DiscreteColormap: str input, N cycling, copy, truncate, cut, shifted, append, to_discrete, reversed
        dc = DiscreteColormap(
            ["#ff0000", "#00ff00", "#0000ff", "#ffff00"], name="dc4", alpha=0.8
        )
        assert dc.monochrome is False
        assert len(dc.colors()) == 4 and len(dc.colors(2)) == 2
        assert dc.sample_rgba(0.0)[0] == pytest.approx(1.0)
        assert DiscreteColormap("#112233", N=3).monochrome is True
        assert dc.copy(name="dc_copy").name == "dc_copy"
        assert len(dc.truncate(0.0, 0.5).colors()) == 2
        assert len(dc.cut(0.5).colors()) < 4
        assert len(dc.cut(0.0).colors()) == 4
        assert dc.shifted(0.0).colors() == dc.colors()
        assert dc.shifted(90.0).colors() != dc.colors()
        assert len(dc.append().colors()) == 4
        dc_merged = dc.append(DiscreteColormap(["#ffffff", "#000000"], name="bw"))
        assert isinstance(dc_merged, DiscreteColormap) and len(dc_merged.colors()) == 6
        cm_mixed = dc.append(Colormap("viridis"), ratios=[1.0, 1.0])
        assert not isinstance(cm_mixed, DiscreteColormap)
        assert len(dc.to_discrete(6).colors()) == 6
        assert len(dc.to_discrete([0.0, 1.0]).colors()) == 2
        assert dc.reversed().colors() == list(reversed(dc.colors()))

        with pytest.raises(ValueError):
            DiscreteColormap([])
        with pytest.raises(ValueError):
            DiscreteColormap(["#ff0000"], N=0)
        with pytest.raises(ValueError):
            DiscreteColormap(["#ff0000"], left=0.9, right=0.1)
        with pytest.raises(ValueError):
            dc.truncate(0.8, 0.2)

    def test_registry_cmaps_cycles_colors_and_fonts(self, tmp_path: Path) -> None:
        try:
            register_cmaps({"_w1_cm_dict": ["#111111", "#eeeeee"]})
            register_cmaps([Colormap(["#ff0000", "#0000ff"], name="_w1_cm_seq")])
            assert "_w1_cm_dict" in _CUSTOM_CMAPS and "_w1_cm_seq" in _CUSTOM_CMAPS
            # Lookup custom colormap via Colormap(name + suffix)
            cm_s = Colormap("_w1_cm_dict_r_s")
            assert cm_s.reverse is True and cm_s.cyclic is True
            with pytest.raises(TypeError):
                register_cmaps("bad")  # type: ignore[arg-type]

            register_cycles({"_w1_cyc_dict": ["#112233", "#445566"]})
            from plotato._colors_cycle import Cycle

            register_cycles([Cycle(["#aabbcc", "#ddeeff"], name="_w1_cyc_seq")])
            assert "_w1_cyc_dict" in _CUSTOM_CYCLES and "_w1_cyc_seq" in _CUSTOM_CYCLES
            with pytest.raises(TypeError):
                register_cycles("bad")  # type: ignore[arg-type]

            register_colors({"_w1_mycolor": (0.1, 0.2, 0.3, 0.5)})
            assert _CUSTOM_COLORS["_w1_mycolor"] == "#1a334c80"
            with pytest.raises(TypeError):
                register_colors(["#ffffff"])  # type: ignore[arg-type]

            # Font discovery from directory and explicit file path (fallback to stem on dummy ttf)
            f1 = tmp_path / "WaveOneSans.ttf"
            f1.write_bytes(b"not a real ttf")
            f2 = tmp_path / "WaveOneMono.otf"
            f2.write_bytes(b"")
            (tmp_path / "ignored.txt").write_text("hi")
            names_dir = register_fonts(tmp_path)
            assert "WaveOneSans" in names_dir and "WaveOneMono" in names_dir
            names_file = register_fonts([f1, tmp_path / "does_not_exist"])
            assert names_file == ["WaveOneSans"]
        finally:
            for k in ("_w1_cm_dict", "_w1_cm_seq"):
                _CUSTOM_CMAPS.pop(k, None)
            for k in ("_w1_cyc_dict", "_w1_cyc_seq"):
                _CUSTOM_CYCLES.pop(k, None)
            _CUSTOM_COLORS.pop("_w1_mycolor", None)
            for k in ("WaveOneSans", "waveonesans", "WaveOneMono", "waveonemono"):
                _CUSTOM_FONTS.pop(k, None)
