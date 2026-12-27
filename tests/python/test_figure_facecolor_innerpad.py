"""Tests for public Figure.set_facecolor/get_facecolor and tight=True innerpad gutters."""

from __future__ import annotations

import importlib
import inspect
import io
import json
import typing
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from PIL import Image

import plotato as plt
from plotato.figure import Figure


def _decode_png(data: bytes) -> np.ndarray:
    with Image.open(io.BytesIO(data)) as img:
        return np.asarray(img.convert("RGBA"), dtype=np.uint8)


class TestFigureFacecolor:
    """Public Figure.set_facecolor / Figure.get_facecolor parity & backend coverage."""

    def test_zero_drift_metadata_and_chaining(self) -> None:
        assert Figure.__mro__[0] is Figure
        assert Figure.__mro__[-1] is object
        for name in ("set_facecolor", "get_facecolor"):
            fn = getattr(Figure, name)
            assert fn.__module__ == "plotato.figure"
            assert fn.__qualname__ == f"Figure.{name}"
            if hasattr(fn.__code__, "co_qualname"):
                assert fn.__code__.co_qualname == f"Figure.{name}"
            hints = typing.get_type_hints(fn)
            assert "return" in hints
            src = inspect.getsource(fn)
            assert f"def {name}" in src
            doc = inspect.getdoc(fn) or ""
            assert "\n" in doc and "Example" in doc

        fig, _ = plt.subplots()
        assert fig.set_facecolor("#f5f5f5") is fig
        assert fig.get_facecolor() == "#f5f5f5"

    def test_supported_color_formats_and_theme_reset(self) -> None:
        fig, _ = plt.subplots()
        assert fig.get_facecolor() == "#ffffff"

        cases: list[tuple[object, str]] = [
            ("#F5F0E6", "#f5f0e6"),
            ("#abc", "#aabbcc"),
            ("#11223380", "#11223380"),
            ("#1238", "#11223388"),
            ("white", "#ffffff"),
            ("tab:blue", "#1f77b4"),
            ("0.95", "#f2f2f2"),
            ("0.0", "#000000"),
            ("1.0", "#ffffff"),
            ("none", "none"),
            ("transparent", "none"),
            ((0.95, 0.9, 0.85), "#f2e6d9"),
            ((0.2, 0.4, 0.6, 0.5), "#33669980"),
            ((0.2, 0.4, 0.6, 0.0), "none"),
            (np.array([0.5, 0.25, 0.75]), "#8040bf"),
            (("tab:blue", 0.5), "#1f77b480"),
            (("#11223300", 0.5), "#11223380"),
            (((1.0, 0.0, 0.0, 0.0), 0.5), "#ff000080"),
        ]
        for raw, expected in cases:
            assert fig.set_facecolor(raw) is fig
            assert fig.get_facecolor() == expected, f"Mismatch for {raw!r}"

        # Reset to theme default with None
        fig.set_facecolor(None)
        assert fig._handle.get_figure_facecolor_override() is None
        assert fig.get_facecolor() == "#ffffff"

        # Switching theme after reset reflects the new theme default
        fig.format(theme="dark")
        assert fig.get_facecolor() == "#121418"
        fig.set_facecolor("#fafafa")
        assert fig.get_facecolor() == "#fafafa"
        fig.set_facecolor(None)
        assert fig.get_facecolor() == "#121418"

    @pytest.mark.parametrize(
        "bad_color",
        [
            "not-a-color",
            "",
            "   ",
            "#12",
            "##123456",
            "#zzzzzz",
            "1.5",
            "-0.1",
            "nan",
            (2.0, 0.0, 0.0),
            (-0.1, 0.0, 0.0),
            (float("nan"), 0.0, 0.0),
            (0.5,),
            (0.1, 0.2, 0.3, 0.4, 0.5),
            (True, False, True),
            ("white", 1.5),
            ("white", -0.2),
            np.array([0.1 + 2j, 0.2, 0.3]),
            (np.array(2), 0.4),
            (10**400, 0, 0),
            (np.timedelta64(4, "s"), 0, 0),
            ("red", np.complex128(0.5 + 2j)),
            np.zeros((2, 3)),
            123,
            {"r": 1.0},
        ],
    )
    def test_invalid_color_raises_value_error_without_mutating(
        self, bad_color: object
    ) -> None:
        fig, _ = plt.subplots()
        fig.set_facecolor("#f5f0e6")
        with pytest.raises(ValueError):
            fig.set_facecolor(bad_color)
        assert fig.get_facecolor() == "#f5f0e6"

    def test_entry_points_consistent_across_subplots_figure_and_format(self) -> None:
        # plt.subplots(facecolor=...) sets figure facecolor without setting axes facecolor
        fig1, ax1 = plt.subplots(facecolor="#f5f0e6")
        assert fig1.get_facecolor() == "#f5f0e6"
        spec1 = json.loads(fig1.to_json())
        assert spec1["axes"][0]["config"].get("facecolor") is None

        # plt.figure(facecolor=...) persists across fig.subplots(1, 2)
        fig2 = plt.figure(facecolor="0.95")
        assert fig2.get_facecolor() == "#f2f2f2"
        axs2 = fig2.subplots(1, 2)
        assert len(axs2) == 2
        assert fig2.get_facecolor() == "#f2f2f2"

        # fig.set_facecolor() before fig.subplots() persists too
        fig3 = plt.figure()
        fig3.set_facecolor("tab:blue")
        fig3.subplots(1, 2)
        assert fig3.get_facecolor() == "#1f77b4"

        # fig.set_facecolor(None) clears stored default before fig.subplots()
        fig4 = plt.figure(facecolor="#f5f0e6")
        fig4.set_facecolor(None)
        fig4.subplots(1, 2)
        assert fig4._handle.get_figure_facecolor_override() is None
        assert fig4.get_facecolor() == "#ffffff"

        # fig.format(facecolor=...) still broadcasts axes facecolor without clobbering figure facecolor
        fig5, _ = plt.subplots(1, 2, facecolor="#f5f0e6")
        fig5.format(facecolor="#e8edf2")
        assert fig5.get_facecolor() == "#f5f0e6"
        spec5 = json.loads(fig5.to_json())
        for ax_spec in spec5["axes"]:
            assert ax_spec["config"]["facecolor"] is not None

    def test_exports_and_save_override_restore(self, tmp_path: Path) -> None:
        fig, ax = plt.subplots(figsize=(3.6, 2.4))
        ax.plot([0, 1, 2], [0.2, 1.0, 0.5], color="#1d4e89", lw=1.8)
        fig.set_facecolor("#F5F0E6")

        # 1. SVG
        svg = fig.to_svg()
        assert 'fill="#f5f0e6"' in svg

        # 2. CPU PNG
        rgba_cpu = _decode_png(fig.to_png(dpi=100, backend="cpu"))
        assert abs(int(rgba_cpu[0, 0, 0]) - 0xF5) <= 3
        assert abs(int(rgba_cpu[0, 0, 1]) - 0xF0) <= 3
        assert abs(int(rgba_cpu[0, 0, 2]) - 0xE6) <= 3
        assert int(rgba_cpu[0, 0, 3]) == 255

        # 3. WGPU PNG
        rgba_wgpu = _decode_png(fig.to_png(dpi=100, backend="wgpu"))
        assert abs(int(rgba_wgpu[0, 0, 0]) - 0xF5) <= 3
        assert abs(int(rgba_wgpu[0, 0, 1]) - 0xF0) <= 3
        assert abs(int(rgba_wgpu[0, 0, 2]) - 0xE6) <= 3

        # 4. PDF
        pdf_tinted = fig.to_pdf()
        assert pdf_tinted.startswith(b"%PDF-")
        assert len(pdf_tinted) > 1000

        # 5. Typst
        typ_src = fig.to_typst()
        assert "#f5f0e6" in typ_src

        # 6. save(..., transparent=True) exports transparent and restores #f5f0e6
        trans_path = tmp_path / "transparent.png"
        fig.save(trans_path, dpi=100, backend="cpu", transparent=True)
        rgba_trans = _decode_png(trans_path.read_bytes())
        assert int(rgba_trans[0, 0, 3]) == 0
        assert fig.get_facecolor() == "#f5f0e6"
        assert 'fill="#f5f0e6"' in fig.to_svg()

        # 7. save(..., facecolor=..., bbox_inches="tight") overrides temporarily & restores
        override_path = tmp_path / "override.svg"
        fig.save(override_path, facecolor="0.9", bbox_inches="tight")
        override_svg = override_path.read_text(encoding="utf-8")
        assert 'fill="#e6e6e6"' in override_svg
        assert fig.get_facecolor() == "#f5f0e6"
        assert 'fill="#f5f0e6"' in fig.to_svg()

        # 8. set_facecolor("none") renders transparent PNG directly
        fig.set_facecolor("none")
        assert fig.get_facecolor() == "none"
        rgba_none = _decode_png(fig.to_png(dpi=100, backend="cpu"))
        assert int(rgba_none[0, 0, 3]) == 0

    def test_mutable_input_rebuild_patch_and_current_figure_isolation(self) -> None:
        fig_mod = importlib.import_module("plotato.figure")

        # Mutating passed RGB list/ndarray after construction must not affect rebuilds
        for raw_rgb in ([0.1, 0.2, 0.3], np.array([0.1, 0.2, 0.3])):
            fig_m = plt.figure(facecolor=raw_rgb)
            before = fig_m.get_facecolor()
            raw_rgb[0] = 1.0
            fig_m.subplots(1, 2)
            assert fig_m.get_facecolor() == before

        # Rebuilding a grid preserves live handle color across rebuild, apply_patch, and from_json
        for mode in ("rebuild", "patch", "from_json"):
            fig_s = plt.figure(facecolor="#aabbcc")
            if mode == "patch":
                fig_s.apply_patch(
                    [
                        {
                            "op": "replace",
                            "path": "/theme_override/figure_facecolor",
                            "value": {"r": 1.0, "g": 0.0, "b": 0.0, "a": 1.0},
                        }
                    ]
                )
            elif mode == "from_json":
                fig_s = plt.Figure.from_json(fig_s.to_json())
            else:
                fig_s.subplots(2, 1, facecolor="blue")
            expected_fc = fig_s.get_facecolor()
            fig_s.subplots(1, 2)
            assert fig_s.get_facecolor() == expected_fc

        # Invalid constructor facecolor must not corrupt _CURRENT_FIGURE
        anchor = plt.figure()
        with pytest.raises(ValueError):
            plt.subplots(facecolor="not-a-color")
        assert fig_mod._CURRENT_FIGURE is anchor

        # rc["figure.facecolor"] accepts grayscale strings and RGB tuples
        for rc_val in ("0.9", (0.3, 0.2, 0.1)):
            direct = plt.figure(facecolor=rc_val).get_facecolor()
            with plt.rc.context({"figure.facecolor": rc_val}):
                fig_rc, _ = plt.subplots()
                assert fig_rc.get_facecolor() == direct

    @pytest.mark.parametrize(
        "patched,tight", [(False, False), (True, False), (True, True)]
    )
    def test_save_restores_spec_exact_without_quantization_or_leak(
        self, patched: bool, tight: bool
    ) -> None:
        fig, _ = plt.subplots()
        if patched:
            fig.set_facecolor("red")
            fig.apply_patch(
                [
                    {
                        "op": "replace",
                        "path": "/theme_override/figure_facecolor",
                        "value": {
                            "r": 0.1234,
                            "g": 0.54321,
                            "b": 0.654321,
                            "a": 0.98765,
                        },
                    }
                ]
            )
        before_json = fig.to_json()
        with patch.object(fig, "to_svg", side_effect=RuntimeError("mid-save")):
            with pytest.raises(RuntimeError):
                fig.save(
                    io.BytesIO(),
                    format="svg",
                    facecolor="blue",
                    bbox_inches="tight" if tight else None,
                )
        assert fig.to_json() == before_json

    @pytest.mark.parametrize("kind", ["unknown_format", "svg_error"])
    @pytest.mark.parametrize(
        "save_kw",
        [
            {},
            {"facecolor": "red"},
            {"transparent": True},
            {"bbox_inches": "tight"},
        ],
        ids=["plain", "facecolor", "transparent", "tight_bbox"],
    )
    def test_failed_save_does_not_finalize_queued_legend(
        self, save_kw: dict[str, object], kind: str
    ) -> None:
        fig, ax = plt.subplots()
        ax.plot([0, 1], [1, 2], label="first")
        ax.legend(queue=True)
        before_raw = fig._handle.to_json()
        queued_keys = list(fig._guide_queue)

        if kind == "unknown_format":
            with pytest.raises(ValueError, match="Unsupported export"):
                fig.save(io.BytesIO(), format="unsupported", **save_kw)
        else:
            with patch.object(fig, "to_svg", side_effect=RuntimeError("mid-save")):
                with pytest.raises(RuntimeError, match="mid-save"):
                    fig.save(io.BytesIO(), format="svg", **save_kw)

        assert fig._handle.to_json() == before_raw
        assert list(fig._guide_queue) == queued_keys

        # Subsequent labeled series must still be included when the legend eventually flushes
        ax.plot([0, 1], [0, 2], label="second")
        labels = [
            entry["label"]
            for entry in json.loads(fig.to_json())["guides"][0]["Legend"]["entries"]
        ]
        assert labels == ["first", "second"]

    def test_successful_override_save_renders_queued_legend_without_consuming_queue(
        self,
    ) -> None:
        fig, ax = plt.subplots()
        ax.plot([0, 1], [1, 2], label="first")
        ax.legend(queue=True)
        buf = io.StringIO()
        fig.save(buf, format="svg", facecolor="#f5f0e6")
        svg = buf.getvalue()
        assert 'fill="#f5f0e6"' in svg
        assert "first" in svg
        # Live figure queue remains intact for subsequent series
        ax.plot([0, 1], [0, 2], label="second")
        labels = [
            entry["label"]
            for entry in json.loads(fig.to_json())["guides"][0]["Legend"]["entries"]
        ]
        assert labels == ["first", "second"]

    def test_rebuild_preserves_exact_patched_facecolor_channels(self) -> None:
        fig = plt.figure(facecolor="#aabbcc")
        exact = {"r": 0.1234, "g": 0.54321, "b": 0.654321, "a": 0.98765}
        fig.apply_patch(
            [
                {
                    "op": "replace",
                    "path": "/theme_override/figure_facecolor",
                    "value": exact,
                }
            ]
        )
        fig.subplots(1, 2)
        rebuilt_fc = json.loads(fig.to_json())["theme_override"]["figure_facecolor"]
        for ch, val in exact.items():
            assert rebuilt_fc[ch] == pytest.approx(val, abs=1e-6)

    @pytest.mark.parametrize(
        "backend,color,expected",
        [
            ("cpu", "#12345680", (18, 52, 86, 128)),
            ("wgpu", "#12345680", (18, 52, 86, 128)),
            ("typst", "#12345680", (18, 52, 86, 128)),
            ("typst", "none", (0, 0, 0, 0)),
        ],
    )
    def test_partial_alpha_and_transparent_png_parity_across_backends(
        self, backend: str, color: str, expected: tuple[int, int, int, int]
    ) -> None:
        if backend == "typst":
            import shutil

            if shutil.which("typst") is None:
                pytest.skip("typst CLI not installed")
        fig, ax = plt.subplots(figsize=(3, 3), facecolor=color)
        ax.plot([0, 1], [0, 1])
        rgba = _decode_png(fig.to_png(backend=backend, dpi=72))
        px = tuple(int(v) for v in rgba[0, 0])
        assert px == pytest.approx(expected, abs=2)


class TestTightInnerpadGutters:
    """innerpad=... alongside tight=True must preserve auto-expanded inter-panel gutters."""

    def test_tight_true_innerpad_preserves_gutter_for_long_ylabel_and_twinx(
        self,
    ) -> None:
        fig, axs = plt.subplots(
            1, 2, figsize=(6, 3), tight=True, sharey=False, innerpad="4pt"
        )
        axs[0].plot([0, 1, 2], [0.0, 10.0, 20.0])
        axs[1].plot([0, 1, 2], [1000.0, 2000.0, 3000.0])
        axs[0].format(xlabel="Time ($t$)", ylabel="Left primary signal ($y_1$)")
        axs[1].format(
            xlabel="Time ($t$)",
            ylabel="Very long secondary panel ordinate ($y_2$)",
        )

        spec = json.loads(fig.to_json())
        assert spec["grid"]["wspace_pt"] is None
        assert spec["grid"]["hspace_pt"] is None
        assert spec["grid"]["inner_pad_pt"] == pytest.approx(4.0)

        lay = json.loads(fig.layout_json())
        pb0 = lay["axes"][0]["plot_box"]
        pb1 = lay["axes"][1]["plot_box"]
        right_edge_0 = pb0["x"] + pb0["width"]
        gap = pb1["x"] - right_edge_0
        # Gutter must include ticks + ylabel + innerpad (much wider than 4pt)
        assert gap > 25.0
        # Right panel's ylabel must stay strictly to the right of left panel's right edge
        ylabel1 = lay["axes"][1]["ylabel"]
        assert ylabel1 is not None
        assert ylabel1["x"] > right_edge_0 + 2.0

        # Now add a twinx() with its own right-side ticks and ylabel on axs[0]
        ax0_twin = axs[0].twinx()
        ax0_twin.plot([0, 1, 2], [500.0, 600.0, 700.0], color="tab:red")
        ax0_twin.format(ylabel="Twin right axis ($z$)")

        lay_twin = json.loads(fig.layout_json())
        pb0_t = lay_twin["axes"][0]["plot_box"]
        pb1_t = lay_twin["axes"][1]["plot_box"]
        gap_twin = pb1_t["x"] - (pb0_t["x"] + pb0_t["width"])
        assert gap_twin > gap + 15.0

        twin_ylabel = lay_twin["axes"][0]["twin_x"]["label"]
        ylabel1_t = lay_twin["axes"][1]["ylabel"]
        assert twin_ylabel is not None and ylabel1_t is not None
        # Twin right ylabel sits strictly to the left of panel 2's left ylabel
        assert twin_ylabel["x"] < ylabel1_t["x"] - 4.0

    def test_tight_true_innerpad_monotonic_column_and_row_gutters(self) -> None:
        gaps_x: list[float] = []
        gaps_y: list[float] = []
        for pad in ("4pt", "16pt", "36pt"):
            fig, axs = plt.subplots(
                2, 2, figsize=(6.5, 5.0), tight=True, share=False, innerpad=pad
            )
            for idx, ax in enumerate(axs):
                ax.plot([0, 1], [0, idx + 1])
                ax.format(
                    xlabel="X ($x$)",
                    ylabel="Y ($y$)",
                    title=f"Panel {idx + 1}",
                    xticks=[0, 1],
                    yticks=[0, idx + 1],
                )
            spec = json.loads(fig.to_json())
            assert spec["grid"]["wspace_pt"] is None
            assert spec["grid"]["hspace_pt"] is None
            lay = json.loads(fig.layout_json())["axes"]
            gaps_x.append(
                lay[1]["plot_box"]["x"]
                - (lay[0]["plot_box"]["x"] + lay[0]["plot_box"]["width"])
            )
            gaps_y.append(
                lay[2]["plot_box"]["y"]
                - (lay[0]["plot_box"]["y"] + lay[0]["plot_box"]["height"])
            )

        assert gaps_x[0] < gaps_x[1] < gaps_x[2]
        assert gaps_y[0] < gaps_y[1] < gaps_y[2]
        assert gaps_x[2] - gaps_x[0] == pytest.approx(32.0, abs=1.0)
        assert gaps_y[2] - gaps_y[0] == pytest.approx(32.0, abs=1.0)

    def test_tight_false_innerpad_uses_exact_spacing(self) -> None:
        fig, axs = plt.subplots(1, 2, figsize=(6, 3), tight=False, innerpad="24pt")
        axs[0].plot([0, 1], [0, 1])
        axs[1].plot([0, 1], [0, 1])
        lay = json.loads(fig.layout_json())["axes"]
        gap = lay[1]["plot_box"]["x"] - (
            lay[0]["plot_box"]["x"] + lay[0]["plot_box"]["width"]
        )
        assert gap == pytest.approx(24.0, abs=0.5)

    def test_tight_true_explicit_wspace_still_honored(self) -> None:
        fig, axs = plt.subplots(1, 2, figsize=(6, 3), tight=True, wspace="4.8em")
        axs[0].plot([0, 1], [0, 1])
        axs[1].plot([0, 1], [0, 1])
        expected_pt = 4.8 * float(plt.rc["font.size"])
        spec = json.loads(fig.to_json())
        assert spec["grid"]["wspace_pt"] == pytest.approx(expected_pt, abs=0.1)
        lay = json.loads(fig.layout_json())["axes"]
        gap = lay[1]["plot_box"]["x"] - (
            lay[0]["plot_box"]["x"] + lay[0]["plot_box"]["width"]
        )
        assert gap == pytest.approx(expected_pt, abs=0.5)

    def test_figure_format_innerpad_matches_subplots_behavior(self) -> None:
        # tight=True: fig.format(innerpad="4pt") sets inner_pad_pt only
        fig_sub, axs_sub = plt.subplots(
            1, 2, figsize=(6, 3), tight=True, sharey=False, innerpad="4pt"
        )
        fig_fmt, axs_fmt = plt.subplots(1, 2, figsize=(6, 3), tight=True, sharey=False)
        for axs in (axs_sub, axs_fmt):
            axs[0].plot([0, 1], [0, 10])
            axs[1].plot([0, 1], [100, 200])
            axs[1].format(ylabel="Formatted panel ($y_2$)")
        fig_fmt.format(innerpad="4pt")

        spec_fmt = json.loads(fig_fmt.to_json())
        assert spec_fmt["grid"]["wspace_pt"] is None
        assert spec_fmt["grid"]["hspace_pt"] is None
        assert spec_fmt["grid"]["inner_pad_pt"] == pytest.approx(4.0)

        lay_sub = json.loads(fig_sub.layout_json())["axes"]
        lay_fmt = json.loads(fig_fmt.layout_json())["axes"]
        gap_sub = lay_sub[1]["plot_box"]["x"] - (
            lay_sub[0]["plot_box"]["x"] + lay_sub[0]["plot_box"]["width"]
        )
        gap_fmt = lay_fmt[1]["plot_box"]["x"] - (
            lay_fmt[0]["plot_box"]["x"] + lay_fmt[0]["plot_box"]["width"]
        )
        assert gap_fmt == pytest.approx(gap_sub, abs=0.5)
        assert gap_fmt > 25.0

        # tight=False: fig.format(innerpad="24pt") sets exact 24pt spacing
        fig_nf, axs_nf = plt.subplots(1, 2, figsize=(6, 3), tight=False)
        axs_nf[0].plot([0, 1], [0, 1])
        axs_nf[1].plot([0, 1], [0, 1])
        fig_nf.format(innerpad="24pt")
        lay_nf = json.loads(fig_nf.layout_json())["axes"]
        gap_nf = lay_nf[1]["plot_box"]["x"] - (
            lay_nf[0]["plot_box"]["x"] + lay_nf[0]["plot_box"]["width"]
        )
        assert gap_nf == pytest.approx(24.0, abs=0.5)

    def test_rc_subplots_innerpad_and_outerpad_preserve_tight_chrome(self) -> None:
        with plt.rc.context({"subplots.innerpad": "20pt"}):
            fig_rc, axs_rc = plt.subplots(
                1, 2, figsize=(6, 3), tight=True, sharey=False
            )
            axs_rc[0].plot([0, 1], [0, 10])
            axs_rc[1].plot([0, 1], [100, 200])
            axs_rc[1].format(ylabel="RC innerpad ($y_2$)")
            spec_rc = json.loads(fig_rc.to_json())
            assert spec_rc["grid"]["wspace_pt"] is None
            assert spec_rc["grid"]["hspace_pt"] is None
            assert spec_rc["grid"]["inner_pad_pt"] == pytest.approx(20.0)
            lay_rc = json.loads(fig_rc.layout_json())["axes"]
            assert lay_rc[1]["ylabel"]["x"] > (
                lay_rc[0]["plot_box"]["x"] + lay_rc[0]["plot_box"]["width"] + 15.0
            )

        # outerpad="4pt" under tight=True must still preserve outer left ylabel inside canvas
        fig_out, axs_out = plt.subplots(
            1, 2, figsize=(6, 3), tight=True, outerpad="4pt", innerpad="4pt"
        )
        axs_out[0].plot([0, 1], [0, 1000])
        axs_out[0].format(ylabel="Outer margin label ($y$)")
        lay_out = json.loads(fig_out.layout_json())["axes"]
        assert lay_out[0]["ylabel"]["x"] > 4.0

    @pytest.mark.parametrize("old,new", [(False, True), (True, False), (None, False)])
    def test_figure_format_switches_tight_mode_cleanly(
        self, old: bool | None, new: bool
    ) -> None:
        def _make(**kw: object) -> Figure:
            f, axs = plt.subplots(1, 2, sharey=False, figsize=(6, 3), **kw)
            axs[0].plot([0, 1, 2], [0, 10, 20])
            axs[1].plot([0, 1, 2], [1000, 2000, 3000])
            axs.format(xlabel="Time ($t$)", xticks=[0, 1, 2])
            axs[0].format(ylabel="Left signal ($y_1$)", yticks=[0, 10, 20])
            axs[1].format(
                ylabel="Secondary panel signal ($y_2$)", yticks=[1000, 2000, 3000]
            )
            tw = axs[0].twinx()
            tw.plot([0, 1, 2], [500, 600, 700], color="tab:red")
            tw.format(ylabel="Twin right axis ($z$)", yticks=[500, 600, 700])
            return f

        def _measure(f: Figure) -> tuple[object, ...]:
            g = json.loads(f.to_json())["grid"]
            a, b = json.loads(f.layout_json())["axes"]
            pb = a["plot_box"]
            gap = b["plot_box"]["x"] - pb["x"] - pb["width"]
            delta = b["ylabel"]["x"] - a["twin_x"]["label"]["x"]
            return (
                g["inner_pad_pt"],
                g["wspace_pt"],
                g["hspace_pt"],
                round(gap, 2),
                round(delta, 2),
            )

        fig = _make(tight=old, innerpad="4pt")
        fig.format(tight=new, innerpad="8pt")
        assert _measure(fig) == _measure(_make(tight=new, innerpad="8pt"))

    @pytest.mark.parametrize("axis", ["wspace", "hspace"])
    def test_format_innerpad_preserves_explicit_wspace_or_hspace(
        self, axis: str
    ) -> None:
        fig, _ = plt.subplots(2, 2, tight=False, innerpad="4pt", **{axis: "38pt"})
        fig.format(innerpad="8pt")
        grid = json.loads(fig.to_json())["grid"]
        assert grid[f"{axis}_pt"] == pytest.approx(38.0)
        other = "hspace" if axis == "wspace" else "wspace"
        assert grid[f"{other}_pt"] == pytest.approx(8.0)

    def test_rc_tight_false_lifetime_preserved_after_context_exit(self) -> None:
        with plt.rc.context({"subplots.tight": False, "subplots.innerpad": "12pt"}):
            fig, axs = plt.subplots(1, 2, figsize=(6, 3), sharey=False)
            axs[0].plot([0, 1], [0, 10])
            axs[1].plot([0, 1], [100, 200])
            axs[1].format(ylabel="RC lifetime ($y_2$)")
        fig.format(innerpad="20pt")
        lay = json.loads(fig.layout_json())["axes"]
        gap = lay[1]["plot_box"]["x"] - (
            lay[0]["plot_box"]["x"] + lay[0]["plot_box"]["width"]
        )
        assert gap == pytest.approx(20.0, abs=0.5)
