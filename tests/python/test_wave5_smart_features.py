"""Wave 5B tests: auto-contrast 2D labels, spine bounds, inbounds, _s cmaps, fonts, half & split violins."""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

import numpy as np
import plotato as pt
import pytest
from plotato import _plotato as _native


def _find_system_ttf() -> Path | None:
    candidates = (
        "/usr/share/fonts/TTF/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/liberation/LiberationSans-Regular.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        "/usr/share/fonts/noto/NotoSans-Regular.ttf",
        "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
    )
    for cand in candidates:
        p = Path(cand)
        if p.is_file():
            return p
    for root in (Path("/usr/share/fonts"), Path("/usr/local/share/fonts")):
        if root.is_dir():
            for p in root.rglob("*.ttf"):
                if p.is_file() and p.stat().st_size > 0:
                    return p
    return None


def _color_dict_to_hex(col: object) -> str:
    if isinstance(col, str):
        return col.lower()
    if isinstance(col, dict):
        r = int(round(float(col["r"]) * 255.0))
        g = int(round(float(col["g"]) * 255.0))
        b = int(round(float(col["b"]) * 255.0))
        return f"#{r:02x}{g:02x}{b:02x}"
    raise TypeError(f"Unexpected color representation: {col!r}")


def _annotation_text_colors(fig: pt.Figure) -> dict[str, str]:
    spec = json.loads(fig.to_json())
    out: dict[str, str] = {}
    for ann in spec["axes"][0]["annotations"]:
        if isinstance(ann, dict) and "text" in ann and "color" in ann:
            out[str(ann["text"])] = _color_dict_to_hex(ann["color"])
    return out


# ---------------------------------------------------------------------------
# 1. Auto-Contrast Cell Labels on 2D Plots (heatmap, pcolormesh, imshow)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("method", ["heatmap", "pcolormesh", "imshow"])
def test_2d_labels_auto_contrast_and_explicit_override(method: str) -> None:
    mat = np.array([[0.0, 1.0], [0.05, 0.95]], dtype=np.float64)

    fig, ax = pt.subplots()
    if method == "heatmap":
        ax.heatmap(mat, cmap="Viridis", labels=True, fmt=".2f")
    elif method == "pcolormesh":
        ax.pcolormesh(mat, cmap="Viridis", labels=True, labels_kw={"fmt": ".2f"})
    else:
        ax.imshow(mat, cmap="Viridis", labels=True, labels_kw={"fmt": ".2f"})

    colors = _annotation_text_colors(fig)
    assert colors["0.00"] == "#ffffff"
    assert colors["0.05"] == "#ffffff"
    assert colors["1.00"] == "#111827"
    assert colors["0.95"] == "#111827"

    svg = fig.to_svg()
    assert "<svg" in svg
    assert "0.00" in svg
    assert "1.00" in svg
    pt.close(fig)

    # Explicit color in labels_kw must override automatic contrast on all cells
    fig2, ax2 = pt.subplots()
    if method == "heatmap":
        ax2.heatmap(
            mat,
            cmap="Viridis",
            labels=True,
            fmt=".2f",
            labels_kw={"color": "#ff0000"},
        )
    elif method == "pcolormesh":
        ax2.pcolormesh(
            mat,
            cmap="Viridis",
            labels=True,
            labels_kw={"fmt": ".2f", "color": "#ff0000"},
        )
    else:
        ax2.imshow(
            mat,
            cmap="Viridis",
            labels=True,
            labels_kw={"fmt": ".2f", "color": "#ff0000"},
        )

    colors2 = _annotation_text_colors(fig2)
    assert set(colors2.values()) == {"#ff0000"}
    assert len(colors2) == 4
    pt.close(fig2)


def test_2d_labels_respect_alpha_and_skip_nan() -> None:
    mat = np.array([[0.0, np.nan], [0.0, 1.0]], dtype=np.float64)
    # Very translucent dark cell over white background blends bright -> dark text
    fig, ax = pt.subplots()
    ax.imshow(mat, cmap="Viridis", alpha=0.1, labels=True, labels_kw={"fmt": ".1f"})
    colors = _annotation_text_colors(fig)
    assert "nan" not in {k.lower() for k in colors}
    assert colors["0.0"] == "#111827"
    assert colors["1.0"] == "#111827"
    pt.close(fig)


# ---------------------------------------------------------------------------
# 2. True xbounds / ybounds Spine Clipping & 1D inbounds=True
# ---------------------------------------------------------------------------


def test_xbounds_ybounds_set_spine_bounds_without_modifying_xlim_ylim() -> None:
    fig, ax = pt.subplots()
    ax.plot([0.0, 2.0, 4.0], [0.0, 0.5, 1.0])
    ax.format(xbounds=(1, 3), ybounds=(0.2, 0.8))

    spec = json.loads(fig.to_json())
    cfg = spec["axes"][0]["config"]
    assert cfg["x_bounds"] == [1.0, 3.0]
    assert cfg["y_bounds"] == [0.2, 0.8]
    assert cfg["xlim"] is None
    assert cfg["ylim"] is None

    # Explicit xlim/ylim must remain untouched when xbounds/ybounds are updated
    ax.format(xlim=(-1.0, 5.0), ylim=(-0.5, 1.5))
    ax.format(xbounds=(0.5, 3.5), ybounds=(0.1, 0.9))
    spec2 = json.loads(fig.to_json())
    cfg2 = spec2["axes"][0]["config"]
    assert cfg2["xlim"] == [-1.0, 5.0]
    assert cfg2["ylim"] == [-0.5, 1.5]
    assert cfg2["x_bounds"] == [0.5, 3.5]
    assert cfg2["y_bounds"] == [0.1, 0.9]
    pt.close(fig)


def test_1d_plot_and_scatter_inbounds_clips_auto_y_to_xlim_slice() -> None:
    x = np.array([0.0, 2.0, 3.0, 4.0, 10.0])
    y = np.array([-250.0, 10.0, 15.0, 20.0, 400.0])

    # Without inbounds, Y spans the full [-250, 400] outliers
    fig_full, ax_full = pt.subplots()
    ax_full.plot(x, y)
    ax_full.format(xlim=(2.0, 4.0))
    lay_full = json.loads(fig_full.layout_json())["axes"][0]
    assert lay_full["y_bounds"][0] < -200.0
    assert lay_full["y_bounds"][1] > 350.0
    pt.close(fig_full)

    # With plot(..., inbounds=True), Y auto-clips strictly to the [2, 4] slice [10, 20]
    fig_in, ax_in = pt.subplots()
    ax_in.plot(x, y, inbounds=True)
    ax_in.format(xlim=(2.0, 4.0))
    spec_in = json.loads(fig_in.to_json())
    assert spec_in["axes"][0]["config"]["inbounds"] is True
    lay_in = json.loads(fig_in.layout_json())["axes"][0]
    assert lay_in["y_bounds"][0] == pytest.approx(9.5, abs=1e-6)
    assert lay_in["y_bounds"][1] == pytest.approx(20.5, abs=1e-6)
    pt.close(fig_in)

    # Same for scatter(..., inbounds=True) + format(xlim=...)
    fig_sc, ax_sc = pt.subplots()
    ax_sc.scatter(x, y, inbounds=True)
    ax_sc.format(xlim=(2.0, 4.0))
    lay_sc = json.loads(fig_sc.layout_json())["axes"][0]
    assert lay_sc["y_bounds"][0] == pytest.approx(9.5, abs=1e-6)
    assert lay_sc["y_bounds"][1] == pytest.approx(20.5, abs=1e-6)
    pt.close(fig_sc)

    # Also supported directly on ax.format(xlim=..., inbounds=True)
    fig_fmt, ax_fmt = pt.subplots()
    ax_fmt.plot(x, y)
    ax_fmt.format(xlim=(2.0, 4.0), inbounds=True)
    lay_fmt = json.loads(fig_fmt.layout_json())["axes"][0]
    assert lay_fmt["y_bounds"][0] == pytest.approx(9.5, abs=1e-6)
    assert lay_fmt["y_bounds"][1] == pytest.approx(20.5, abs=1e-6)
    pt.close(fig_fmt)


# ---------------------------------------------------------------------------
# 3. Cyclic _s Colormap Shift Suffix in Python
# ---------------------------------------------------------------------------


def test_cyclic_shift_suffix_colormap_and_rendering() -> None:
    tw = pt.Colormap("twilight")
    tw_s = pt.Colormap("twilight_s")
    tw_S = pt.Colormap("twilight_S")
    assert tw_s.to_plotato_name() == "twilight_s"
    assert tw_S.to_plotato_name() == "twilight_s"
    assert not tw_s.is_custom_or_sliced()
    assert tw_s.sample_rgba(0.0) == pytest.approx(tw.sample_rgba(0.5), abs=1e-6)
    assert tw_s.sample_rgba(0.5) == pytest.approx(tw.sample_rgba(0.0), abs=1e-6)
    assert tw_s.to_lut(256) == tw_S.to_lut(256)

    # Combined _r_s and _s_r suffixes commute and pass natively to Rust
    hsv_rs = pt.Colormap("hsv_r_s")
    hsv_sr = pt.Colormap("hsv_s_r")
    assert hsv_rs.to_plotato_name() == "hsv_r_s"
    assert hsv_sr.to_plotato_name() == "hsv_r_s"
    assert not hsv_rs.is_custom_or_sliced()
    assert hsv_rs.to_lut(256) == hsv_sr.to_lut(256)

    # phase_s, BuRd_s, and double-shift cancellation
    assert pt.colors.resolve_cmap_name("twilight_s") == "twilight_s"
    assert pt.colors.resolve_cmap_name("phase_s") == "phase_s"
    assert pt.colors.resolve_cmap_name("hsv_r_s") == "hsv_r_s"
    assert pt.colors.resolve_cmap_name("hsv_s_r") == "hsv_r_s"
    assert pt.colors.resolve_cmap_name("BuRd_s") == "BuRd_s"
    assert pt.colors.resolve_cmap_name("twilight_s_s") == "twilight"

    burd = pt.Colormap("BuRd")
    burd_s = pt.Colormap("BuRd_s")
    assert burd_s.to_plotato_name() == "BuRd_s"
    assert burd_s.sample_rgba(0.0) == pytest.approx(burd.sample_rgba(0.5), abs=1e-6)

    # Rendering with twilight_s / hsv_r_s passes natively to Rust (no custom LUT)
    z = np.linspace(0.0, 1.0, 16).reshape(4, 4)
    for cname in ("twilight_s", "hsv_r_s", "phase_s", "BuRd_s"):
        fig, ax = pt.subplots()
        m = ax.imshow(z, cmap=cname)
        assert m.colormap == cname
        spec = json.loads(fig.to_json())
        assert spec["custom_colormaps"] == {}
        svg = fig.to_svg()
        assert "<svg" in svg
        pt.close(fig)

    # Custom colormap with _s / _r_s suffixes
    pt.register_cmaps({"Wave5Custom": ["#000000", "#ff0000", "#ffffff"]})
    try:
        cm_base = pt.Colormap("Wave5Custom")
        cm_shift = pt.Colormap("Wave5Custom_s")
        assert cm_shift.sample_rgba(0.0) == pytest.approx(
            cm_base.sample_rgba(0.5), abs=1e-2
        )
    finally:
        from plotato.colors import _CUSTOM_CMAPS

        _CUSTOM_CMAPS.pop("Wave5Custom", None)


# ---------------------------------------------------------------------------
# 4. Python register_fonts(*paths) Wired to Rust Font Registry
# ---------------------------------------------------------------------------


def test_register_fonts_wired_to_rust_registry(tmp_path: Path) -> None:
    _native.clear_registered_fonts()
    try:
        assert _native.registered_font_paths() == []

        # Missing path raises ValueError
        with pytest.raises(ValueError):
            pt.register_fonts(tmp_path / "does_not_exist.ttf")

        # Non-font garbage file raises ValueError
        bad_file = tmp_path / "not_a_font.txt"
        bad_file.write_text("hello world", encoding="utf-8")
        with pytest.raises(ValueError):
            pt.register_fonts(bad_file)

        sys_ttf = _find_system_ttf()
        if sys_ttf is not None:
            # Registering a real .ttf file
            n1 = pt.register_fonts(sys_ttf)
            assert n1 == 1
            paths = _native.registered_font_paths()
            assert len(paths) == 1
            assert Path(paths[0]).resolve() == sys_ttf.resolve()

            # Re-registering the same file deduplicates (returns 0)
            n2 = pt.register_fonts(str(sys_ttf))
            assert n2 == 0

            # Registering a directory containing a copied .ttf
            font_dir = tmp_path / "fonts"
            font_dir.mkdir()
            copied = font_dir / "CopiedTestFont.ttf"
            shutil.copy2(sys_ttf, copied)
            n_dir = pt.register_fonts(font_dir)
            assert n_dir == 1
            assert len(_native.registered_font_paths()) == 2
    finally:
        _native.clear_registered_fonts()
        assert _native.registered_font_paths() == []


# ---------------------------------------------------------------------------
# 5. Half & Split Violin Plots (side="low"|"high"|"both", split=True)
# ---------------------------------------------------------------------------


def _svg_violin_polygons(svg: str) -> list[str]:
    return re.findall(r'<polygon[^>]*\spoints="([^"]+)"', svg)


def _polygon_x_bounds(points_attr: str) -> tuple[float, float]:
    xs = [float(pair.split(",")[0]) for pair in points_attr.strip().split()]
    return min(xs), max(xs)


def test_half_violin_sides_distinct_svg_and_valid_pdf_cpu_png() -> None:
    rng = np.random.default_rng(42)
    data = [
        rng.normal(0.0, 0.8, size=120),
        rng.normal(1.5, 1.1, size=120),
    ]

    polys_by_side: dict[str, list[str]] = {}
    for side in ("low", "high", "both"):
        fig, ax = pt.subplots()
        ax.violinplot(data, side=side)
        ax.format(xlim=(-0.6, 1.6))

        spec = json.loads(fig.to_json())
        violin_series = [s for s in spec["axes"][0]["series"] if "ViolinPlot" in s]
        assert len(violin_series) == 2
        for s in violin_series:
            assert s["ViolinPlot"]["side"] == side

        svg = fig.to_svg()
        assert "<svg" in svg
        polys = _svg_violin_polygons(svg)
        assert len(polys) == 2
        polys_by_side[side] = polys

        pdf_bytes = fig.to_pdf()
        assert pdf_bytes.startswith(b"%PDF")
        assert len(pdf_bytes) > 500

        png_bytes = fig.to_png(dpi=96, backend="cpu")
        assert png_bytes.startswith(b"\x89PNG\r\n\x1a\n")
        assert len(png_bytes) > 500
        pt.close(fig)

    # Low, high, and both violin KDE polygons must all be distinct
    assert polys_by_side["low"] != polys_by_side["high"]
    assert polys_by_side["low"] != polys_by_side["both"]
    assert polys_by_side["high"] != polys_by_side["both"]

    # Geometric check: for each violin, low half extends left of center and high half right
    for idx in range(2):
        lo_min, lo_max = _polygon_x_bounds(polys_by_side["low"][idx])
        hi_min, hi_max = _polygon_x_bounds(polys_by_side["high"][idx])
        both_min, both_max = _polygon_x_bounds(polys_by_side["both"][idx])
        assert lo_max == pytest.approx(hi_min, abs=0.25)
        assert lo_min < lo_max
        assert hi_min < hi_max
        assert both_min == pytest.approx(lo_min, abs=0.25)
        assert both_max == pytest.approx(hi_max, abs=0.25)


def test_split_violin_paired_two_hues_svg_pdf_cpu_png() -> None:
    rng = np.random.default_rng(7)
    cats: list[str] = []
    vals: list[float] = []
    hues: list[str] = []
    for cat_idx, cat in enumerate(("Control", "Treated", "Recovery")):
        for hue_idx, hue in enumerate(("Pre", "Post")):
            samples = rng.normal(loc=cat_idx * 1.2 + hue_idx * 0.6, scale=0.75, size=60)
            cats.extend([cat] * len(samples))
            vals.extend(samples.tolist())
            hues.extend([hue] * len(samples))

    fig, ax = pt.subplots()
    ax.violinplot(x=cats, y=vals, hue=hues, split=True)

    spec = json.loads(fig.to_json())
    violin_series = [
        s["ViolinPlot"] for s in spec["axes"][0]["series"] if "ViolinPlot" in s
    ]
    assert len(violin_series) == 2
    assert violin_series[0]["label"] == "Pre"
    assert violin_series[1]["label"] == "Post"
    assert violin_series[0]["side"] == "low"
    assert violin_series[1]["side"] == "high"
    # Paired split halves must share the exact same category center positions
    assert violin_series[0]["positions"] == violin_series[1]["positions"]
    assert len(violin_series[0]["positions"]) == 3

    svg_split = fig.to_svg()
    assert "<svg" in svg_split
    assert len(_svg_violin_polygons(svg_split)) == 6

    pdf_bytes = fig.to_pdf()
    assert pdf_bytes.startswith(b"%PDF")
    assert len(pdf_bytes) > 500

    png_bytes = fig.to_png(dpi=96, backend="cpu")
    assert png_bytes.startswith(b"\x89PNG\r\n\x1a\n")
    assert len(png_bytes) > 500
    pt.close(fig)

    # Compare against dodged (split=False) to verify split=True alters layout/geometry
    fig_dodged, ax_dodged = pt.subplots()
    ax_dodged.violinplot(x=cats, y=vals, hue=hues, split=False)
    dodged_series = [
        s["ViolinPlot"]
        for s in json.loads(fig_dodged.to_json())["axes"][0]["series"]
        if "ViolinPlot" in s
    ]
    assert len(dodged_series) == 2
    assert dodged_series[0]["positions"] != dodged_series[1]["positions"]
    assert dodged_series[0]["side"] == "both"
    assert dodged_series[1]["side"] == "both"
    assert _svg_violin_polygons(fig_dodged.to_svg()) != _svg_violin_polygons(svg_split)
    pt.close(fig_dodged)


def test_violinplot_invalid_side_raises_value_error() -> None:
    rng = np.random.default_rng(123)
    data = rng.normal(0.0, 1.0, size=40)

    fig, ax = pt.subplots()
    with pytest.raises(ValueError, match="invalid violin side"):
        ax.violinplot(data, side="invalid")
    pt.close(fig)

    # Also verify invalid side is rejected on the grouped/hue code path
    fig2, ax2 = pt.subplots()
    cats = ["A"] * 20 + ["B"] * 20
    vals = rng.normal(0.0, 1.0, size=40)
    hues = ["H1", "H2"] * 20
    with pytest.raises(ValueError, match="invalid violin side"):
        ax2.violinplot(x=cats, y=vals, hue=hues, side="invalid")
    pt.close(fig2)
