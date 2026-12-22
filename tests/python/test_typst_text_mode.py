"""Tests for `text_mode="typst"` / `"plain"` / `"mathtext"` and `rc["text.usetypst"]`."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

import plotato as plt


@pytest.fixture(autouse=True)
def _reset_rc():
    plt.rc.reset()
    yield
    plt.rc.reset()


def _has_typst() -> bool:
    return shutil.which("typst") is not None


def _has_pdftotext() -> bool:
    return shutil.which("pdftotext") is not None


def _extract_pdf_text(pdf_bytes: bytes, tmp_path: Path, name: str = "out.pdf") -> str:
    pdf_path = tmp_path / name
    pdf_path.write_bytes(pdf_bytes)
    res = subprocess.run(
        ["pdftotext", str(pdf_path), "-"],
        check=True,
        capture_output=True,
        text=True,
    )
    return res.stdout


def _base_fig(mode: str | None = None):
    f, a = plt.subplots(figsize=(5, 4), text_mode=mode)
    a.format(xlim=(0, 1), ylim=(0, 1), grid=False, spines=False, xticks=[], yticks=[])
    return f, a


_BLUE_BOX = dict(facecolor="none", edgecolor="blue", pad=2, lw=1)


def _pixel_bbox(mask: np.ndarray) -> tuple[int, int, int, int]:
    ys, xs = np.nonzero(mask)
    assert len(xs) > 0, "expected non-empty pixel mask"
    return int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())


def _decode_png_rgba(png_bytes: bytes) -> np.ndarray:
    from PIL import Image
    import io

    img = Image.open(io.BytesIO(png_bytes)).convert("RGBA")
    return np.asarray(img)


def test_rc_defaults_validation_and_context():
    assert plt.rc["text.usetypst"] is False
    assert plt.rc["text.mode"] == "mathtext"
    assert plt.rc["text.typst.preamble"] == ""

    with plt.rc.context(
        {
            "text.usetypst": True,
            "text.mode": "TYPST",
            "text.typst.preamble": "#let tag(x) = [*#x*]",
        }
    ):
        assert plt.rc["text.usetypst"] is True
        assert plt.rc["text.mode"] == "typst"
        assert plt.rc["text.typst.preamble"] == "#let tag(x) = [*#x*]"

    assert plt.rc["text.usetypst"] is False
    assert plt.rc["text.mode"] == "mathtext"
    assert plt.rc["text.typst.preamble"] == ""

    with pytest.raises(ValueError, match="text.mode"):
        plt.rc["text.mode"] = "bogus"
    with pytest.raises(ValueError, match="text.usetypst"):
        plt.rc["text.usetypst"] = "yes"


def test_text_mode_creation_precedence_and_setters():
    # Default
    fig0, _ = plt.subplots()
    assert fig0.text_mode == "mathtext"
    assert fig0.typst_preamble is None

    # Explicit kwarg on subplots()
    fig1, _ = plt.subplots(
        text_mode="typst",
        typst_preamble="#let accent(x) = text(fill: red, x)",
    )
    assert fig1.text_mode == "typst"
    assert fig1.typst_preamble == "#let accent(x) = text(fill: red, x)"

    # rc["text.usetypst"] = True wins over rc["text.mode"] = "plain",
    # while explicit text_mode kwarg wins over rc["text.usetypst"] = True.
    with plt.rc.context(
        {
            "text.usetypst": True,
            "text.mode": "plain",
            "text.typst.preamble": "#let rc_macro = [*RC*]",
        }
    ):
        fig_rc, _ = plt.subplots()
        assert fig_rc.text_mode == "typst"
        assert fig_rc.typst_preamble == "#let rc_macro = [*RC*]"

        fig_override, _ = plt.subplots(text_mode="plain")
        assert fig_override.text_mode == "plain"
        assert fig_override.typst_preamble == "#let rc_macro = [*RC*]"

    # rc["text.mode"] = "plain" when text.usetypst is False
    with plt.rc.context({"text.mode": "plain"}):
        fig_plain_rc, _ = plt.subplots()
        assert fig_plain_rc.text_mode == "plain"

    # plt.figure(...) -> fig.subplots(...) preserves text_mode and preamble
    fig_f = plt.figure(text_mode="typst", typst_preamble="#let p = 1")
    axs = fig_f.subplots(1, 2)
    assert fig_f.text_mode == "typst"
    assert fig_f.typst_preamble == "#let p = 1"

    # fig.format(...) and ax.format(...) / axs.format(...)
    fig_fmt, ax_fmt = plt.subplots()
    fig_fmt.format(text_mode="typst", typst_preamble="#let f = 2")
    assert fig_fmt.text_mode == "typst"
    assert fig_fmt.typst_preamble == "#let f = 2"

    ax_fmt.format(text_mode="plain")
    assert fig_fmt.text_mode == "plain"

    axs.format(text_mode="mathtext")
    assert fig_f.text_mode == "mathtext"

    # Property setters & fluent methods
    fig_fmt.set_text_mode("typst").set_typst_preamble("#let ok = 1")
    assert fig_fmt.text_mode == "typst"
    assert fig_fmt.typst_preamble == "#let ok = 1"
    fig_fmt.typst_preamble = None
    assert fig_fmt.typst_preamble is None

    # Invalid text_mode raises ValueError
    with pytest.raises(ValueError):
        plt.subplots(text_mode="unknown_mode")
    with pytest.raises(ValueError):
        fig_fmt.set_text_mode("invalid")


def test_json_roundtrip_preserves_text_mode_and_preamble():
    fig, ax = plt.subplots(
        text_mode="typst",
        typst_preamble="#let hi(x) = text(fill: red, x)",
    )
    ax.plot([0, 1, 2], [0, 1, 0.5], label="#hi[*Signal*]")
    ax.set_title("$x_t = frac(a + b, c)$")
    ax.legend()

    raw_json = fig.to_json()
    doc = json.loads(raw_json)
    assert doc["text_mode"] == "typst"
    assert doc["typst_preamble"] == "#let hi(x) = text(fill: red, x)"

    restored = plt.Figure.from_json(raw_json)
    assert restored.text_mode == "typst"
    assert restored.typst_preamble == "#let hi(x) = text(fill: red, x)"
    typ_src = restored.to_typst()
    assert "#let hi(x) = text(fill: red, x)" in typ_src
    assert "[#hi[*Signal*]]" in typ_src

    # Default mathtext omits text_mode from JSON for backwards compatibility
    fig_def, _ = plt.subplots()
    doc_def = json.loads(fig_def.to_json())
    assert "text_mode" not in doc_def
    assert "typst_preamble" not in doc_def


def test_typst_source_generation_and_missing_cli_error(monkeypatch):
    fig, ax = plt.subplots(
        text_mode="typst",
        typst_preamble="#let hi(x) = text(fill: red)[*#x*]",
    )
    ax.plot([0, 1, 2], [1, 3, 2], label="#hi[Curve]")
    ax.set_title("$frac(a + b, c) + sum_(i=1)^n alpha_i$")
    ax.set_xlabel("Phase $phi$")
    ax.set_ylabel("Amplitude")
    ax.legend()

    # to_typst() always works even when typst CLI is missing
    monkeypatch.setattr(shutil, "which", lambda *_a, **_kw: None)
    typ_src = fig.to_typst()
    assert "#let hi(x) = text(fill: red)[*#x*]" in typ_src
    assert "[$frac(a + b, c) + sum_(i=1)^n alpha_i$]" in typ_src
    assert "[#hi[Curve]]" in typ_src

    for fn in (
        lambda: fig.to_pdf(),
        lambda: fig.to_svg(),
        lambda: fig.to_png(dpi=100),
    ):
        with pytest.raises(RuntimeError, match=r"https://typst\.app.*to_typst"):
            fn()

    # Explicit backend overrides still work without typst CLI!
    svg_native = fig.to_svg(backend="svg")
    assert svg_native.startswith("<svg")
    pdf_native = fig.to_pdf(backend="pdf")
    assert pdf_native.startswith(b"%PDF-")
    png_cpu = fig.to_png(dpi=96, backend="cpu")
    assert png_cpu.startswith(b"\x89PNG\r\n\x1a\n")


def test_plain_mode_renders_literal_dollars_across_backends():
    fig, ax = plt.subplots(text_mode="plain")
    ax.plot([0, 1, 2], [5, 7, 10], label="Item $1 - $2")
    ax.set_title("Price: $5 - $10")
    ax.set_xlabel(r"Literal $\frac{a}{b}$")
    ax.legend()

    # SVG preserves literal dollars verbatim
    svg = fig.to_svg()
    assert ">Price: $5 - $10</text>" in svg
    assert ">Item $1 - $2</text>" in svg
    assert r">Literal $\frac{a}{b}$</text>" in svg

    # Typst emits true verbatim literal string content for Plain mode
    typ = fig.to_typst()
    assert '#("Price: $5 - $10")' in typ
    assert '#("Item $1 - $2")' in typ

    # PDF, CPU, WGPU produce valid output distinct from mathtext mode
    fig_math, ax_m = plt.subplots(text_mode="mathtext")
    ax_m.plot([0, 1, 2], [5, 7, 10], label="Item $1 - $2")
    ax_m.set_title("Price: $5 - $10")
    ax_m.set_xlabel(r"Literal $\frac{a}{b}$")
    ax_m.legend()

    pdf_plain = fig.to_pdf()
    pdf_math = fig_math.to_pdf()
    assert pdf_plain.startswith(b"%PDF-")
    assert pdf_plain != pdf_math

    png_cpu_plain = fig.to_png(dpi=96, backend="cpu")
    png_cpu_math = fig_math.to_png(dpi=96, backend="cpu")
    assert png_cpu_plain.startswith(b"\x89PNG\r\n\x1a\n")
    assert png_cpu_plain != png_cpu_math

    png_wgpu_plain = fig.to_png(dpi=96, backend="wgpu")
    png_wgpu_math = fig_math.to_png(dpi=96, backend="wgpu")
    assert png_wgpu_plain.startswith(b"\x89PNG\r\n\x1a\n")
    assert png_wgpu_plain != png_wgpu_math


@pytest.mark.skipif(not _has_typst(), reason="typst CLI not installed")
def test_live_typst_compile_auto_routing_and_save(tmp_path: Path):
    with plt.rc.context(
        {
            "text.usetypst": True,
            "text.typst.preamble": '#let peak_tag(x) = text(fill: rgb("#c62828"), weight: "bold")[#x]',
        }
    ):
        fig, ax = plt.subplots(figsize=(4.0, 3.0))
        ax.plot([0, 1, 2, 3], [0.2, 1.8, 1.1, 2.4], label="#peak_tag[Signal] #super[2]")
        ax.set_title("$x_t = frac(a + b, c) + sum_(i=1)^n alpha_i$")
        ax.set_xlabel("Time $t$ (#text(fill: blue)[s])")
        ax.set_ylabel("Response $y_t$")
        ax.text(
            1.0,
            1.8,
            "#peak_tag[Peak]",
            ha="center",
            va="bottom",
            fontstyle="italic",
            bbox=dict(facecolor="#fff8dc", edgecolor="#333333", pad=3.0),
        )
        ax.legend()

    # Even after exiting rc.context, fig.text_mode == "typst" keeps auto-routing to Typst!
    assert fig.text_mode == "typst"

    pdf_bytes = fig.to_pdf()
    assert pdf_bytes.startswith(b"%PDF-")
    assert len(pdf_bytes) > 1000

    svg_str = fig.to_svg()
    assert "<svg" in svg_str and "</svg>" in svg_str
    # Typst-compiled SVG converts typography to paths/glyphs rather than leaving raw `#peak_tag` text
    assert "#peak_tag" not in svg_str

    png_bytes = fig.to_png(dpi=120)
    assert png_bytes.startswith(b"\x89PNG\r\n\x1a\n")
    rgba = _decode_png_rgba(png_bytes)
    expected_w = round(4.0 * 120)
    expected_h = round(3.0 * 120)
    assert abs(rgba.shape[1] - expected_w) <= 2
    assert abs(rgba.shape[0] - expected_h) <= 2
    # Non-blank image (must contain non-white rendered pixels)
    non_white = np.any(rgba[:, :, :3] < 250, axis=-1)
    assert int(non_white.sum()) > 500

    # fig.save(...) routes .pdf, .svg, .png, .typ cleanly
    for ext, magic in [
        ("pdf", b"%PDF-"),
        ("svg", b"<svg"),
        ("png", b"\x89PNG\r\n\x1a\n"),
        ("typ", b"#set page("),
    ]:
        out_path = tmp_path / f"typst_out.{ext}"
        fig.save(out_path, dpi=120)
        data = out_path.read_bytes()
        assert magic in data[:64], f"unexpected header for .{ext}"

    # Explicit backend overrides bypass Typst compilation
    svg_native = fig.to_svg(backend="svg")
    assert "#peak_tag" in svg_native  # native SVG keeps raw text string
    png_cpu = fig.to_png(dpi=120, backend="cpu")
    assert png_cpu.startswith(b"\x89PNG\r\n\x1a\n")


@pytest.mark.skipif(not _has_typst(), reason="typst CLI not installed")
def test_live_typst_compile_plain_and_mhchem():
    # Plain mode compiles cleanly via Typst backend
    fig_p, ax_p = plt.subplots(text_mode="plain")
    ax_p.plot([0, 1], [5, 10])
    ax_p.set_title("Price: $5 - $10 #tag")
    assert fig_p.to_pdf(backend="typst").startswith(b"%PDF-")

    # MathText mode with \ce{H2O} compiles cleanly via Typst 0.15
    fig_c, ax_c = plt.subplots(text_mode="mathtext")
    ax_c.plot([0, 1], [0, 1], label=r"\ce{H2O}")
    ax_c.set_title(r"Reaction: $\ce{2 H2 + O2 -> 2 H2O}$")
    ax_c.legend()
    assert fig_c.to_pdf(backend="typst").startswith(b"%PDF-")
    assert "<svg" in fig_c.to_svg(backend="typst")
    assert fig_c.to_png(dpi=100, backend="typst").startswith(b"\x89PNG\r\n\x1a\n")


# ---------------------------------------------------------------------------
# Audit regression tests (all 6 blockers + 2 polish items)
# ---------------------------------------------------------------------------


def test_blocker1_multibyte_utf8_escapes_and_unterminated_comments_never_panic():
    for s in [r"\é", "/*é", "//é", r"#text[\é]", r"$\é$"]:
        f, a = _base_fig("typst")
        a.set_title(s)
        a.text(0.5, 0.5, s, bbox=_BLUE_BOX)
        typ_src = f.to_typst()
        assert "#set page(" in typ_src
    if _has_typst():
        f, a = _base_fig("typst")
        a.text(0.5, 0.5, r"\é", bbox=_BLUE_BOX)
        assert f.to_pdf().startswith(b"%PDF-")


def test_blocker2_plain_mode_native_pdf_preserves_literal_fraction(tmp_path: Path):
    f, a = _base_fig("plain")
    a.text(
        0.5,
        0.5,
        r"$\frac{x^2}{y}$",
        ha="center",
        va="center",
        fontsize=18,
        color="red",
        bbox=_BLUE_BOX,
    )
    pdf = f.to_pdf(backend="pdf")
    assert pdf.startswith(b"%PDF-")
    if _has_pdftotext():
        txt = _extract_pdf_text(pdf, tmp_path, "plain_frac.pdf")
        assert r"$\frac{x^2}{y}$" in txt, f"got extracted PDF text: {txt!r}"


def test_blocker3_plain_boxes_and_titlebbox_contain_literal_text_pixels():
    # 1. Direct CPU boxed fraction in Plain mode: red ink must stay strictly inside blue box
    f, a = _base_fig("plain")
    a.text(
        0.5,
        0.5,
        r"$\frac{x^2}{y}$",
        ha="center",
        va="center",
        fontsize=18,
        color="red",
        bbox=_BLUE_BOX,
    )
    rgba = _decode_png_rgba(f.to_png(144, backend="cpu"))
    red = (rgba[:, :, 0] > 170) & (rgba[:, :, 1] < 90) & (rgba[:, :, 2] < 90)
    blue = (rgba[:, :, 2] > 170) & (rgba[:, :, 0] < 90) & (rgba[:, :, 1] < 90)
    rx0, rx1, ry0, ry1 = _pixel_bbox(red)
    bx0, bx1, by0, by1 = _pixel_bbox(blue)
    assert rx0 >= bx0 and rx1 <= bx1 and ry0 >= by0 and ry1 <= by1, (
        f"CPU Plain fraction red=({rx0}..{rx1},{ry0}..{ry1}) escaped blue=({bx0}..{bx1},{by0}..{by1})"
    )

    # 2. Inner title bbox in Plain mode across CPU and Typst: red ink stays inside box
    ft, at = _base_fig("plain")
    at.format(
        title=r"$\alpha\beta\gamma$",
        titleloc="uc",
        titlebbox=True,
        titlecolor="red",
    )
    rgba_cpu = _decode_png_rgba(ft.to_png(144, backend="cpu"))
    red_t = (
        (rgba_cpu[:, :, 0] > 170) & (rgba_cpu[:, :, 1] < 90) & (rgba_cpu[:, :, 2] < 90)
    )
    # Title bbox has a dark gray/black border around the red text
    dark_t = (
        (rgba_cpu[:, :, 0] < 120)
        & (rgba_cpu[:, :, 1] < 120)
        & (rgba_cpu[:, :, 2] < 120)
    )
    rx0, rx1, _, _ = _pixel_bbox(red_t)
    dx0, dx1, _, _ = _pixel_bbox(dark_t)
    assert rx0 >= dx0 and rx1 <= dx1, (
        f"CPU Plain titlebbox red x=({rx0}..{rx1}) escaped border x=({dx0}..{dx1})"
    )


@pytest.mark.skipif(not _has_typst(), reason="typst CLI not installed")
@pytest.mark.parametrize(
    ("mode", "label"),
    [
        ("plain", r"$\alpha\beta\gamma$"),
        ("typst", "#text(fill: red)[*Force* ($x$)]"),
    ],
)
@pytest.mark.parametrize(
    "props",
    [
        dict(arrowstyle="->"),
        dict(arrowstyle="-|>", connectionstyle="arc3,rad=.1"),
    ],
)
def test_blocker3_straight_and_curved_arrows_clip_tightly_to_mode_box(
    mode: str, label: str, props: dict
):
    f, a = _base_fig(mode)
    a.annotate(
        label,
        xy=(0.94, 0.5),
        xytext=(0.38, 0.5),
        ha="center",
        va="center",
        color="red",
        fontsize=13,
        bbox=_BLUE_BOX,
        arrowprops=dict(**props, color="black", lw=1),
    )
    # Test both initial size AND after resize (refreshing custom curved arrow geometry)
    for resize in (False, True):
        if resize:
            f.set_size_inches(6.2, 4.2)
        rgba = _decode_png_rgba(f.to_png(144, backend="typst"))
        red = (rgba[:, :, 0] > 170) & (rgba[:, :, 1] < 90) & (rgba[:, :, 2] < 90)
        blue = (rgba[:, :, 2] > 170) & (rgba[:, :, 0] < 90) & (rgba[:, :, 1] < 90)
        black = (rgba[:, :, 0] < 60) & (rgba[:, :, 1] < 60) & (rgba[:, :, 2] < 60)

        rx0, rx1, _, _ = _pixel_bbox(red)
        bx0, bx1, _, _ = _pixel_bbox(blue)
        kx0, kx1, _, _ = _pixel_bbox(black)

        assert rx0 >= bx0 - 2 and rx1 <= bx1 + 2, (
            f"mode={mode} resize={resize}: red ({rx0}..{rx1}) escaped blue ({bx0}..{bx1})"
        )
        # Arrow shaft must start right outside the right edge of the blue box (no intrusion, no huge gap)
        gap = kx0 - bx1
        assert -2 <= gap <= 20, (
            f"mode={mode} props={props} resize={resize}: arrow shaft start kx0={kx0} vs blue right bx1={bx1} (gap={gap})"
        )
        assert kx1 > bx1 + 40


@pytest.mark.skipif(not _has_typst(), reason="typst CLI not installed")
def test_blocker4_rotated_non_centered_multiline_and_line_comment_typst(tmp_path: Path):
    # 1. Rotated non-centered boxed label: red ink stays strictly inside blue box
    f, a = _base_fig("typst")
    a.text(
        0.5,
        0.5,
        "#text(fill: red)[Tilted]",
        ha="center",
        va="top",
        fontsize=18,
        bbox=_BLUE_BOX,
        rotation=90,
    )
    rgba = _decode_png_rgba(f.to_png(144))
    red = (rgba[:, :, 0] > 170) & (rgba[:, :, 1] < 90) & (rgba[:, :, 2] < 90)
    blue = (rgba[:, :, 2] > 170) & (rgba[:, :, 0] < 90) & (rgba[:, :, 1] < 90)
    rx0, rx1, ry0, ry1 = _pixel_bbox(red)
    bx0, bx1, by0, by1 = _pixel_bbox(blue)
    assert rx0 >= bx0 - 1 and rx1 <= bx1 + 1 and ry0 >= by0 - 1 and ry1 <= by1 + 1, (
        f"Rotated Typst red=({rx0}..{rx1},{ry0}..{ry1}) escaped blue=({bx0}..{bx1},{by0}..{by1})"
    )

    # 2. Multiline "Two\nlines" stays strictly inside its 2-line blue box
    fm, am = _base_fig("typst")
    am.text(
        0.5,
        0.5,
        "#text(fill: red)[Two\nlines]",
        ha="center",
        va="center",
        fontsize=18,
        bbox=_BLUE_BOX,
    )
    rgba_m = _decode_png_rgba(fm.to_png(144))
    red_m = (rgba_m[:, :, 0] > 170) & (rgba_m[:, :, 1] < 90) & (rgba_m[:, :, 2] < 90)
    blue_m = (rgba_m[:, :, 2] > 170) & (rgba_m[:, :, 0] < 90) & (rgba_m[:, :, 1] < 90)
    rx0, rx1, ry0, ry1 = _pixel_bbox(red_m)
    bx0, bx1, by0, by1 = _pixel_bbox(blue_m)
    assert rx0 >= bx0 - 1 and rx1 <= bx1 + 1 and ry0 >= by0 - 1 and ry1 <= by1 + 1, (
        f"Multiline Typst red=({rx0}..{rx1},{ry0}..{ry1}) escaped blue=({bx0}..{bx1},{by0}..{by1})"
    )

    # 3. Trailing `//` line comment compiles cleanly (both regular and italic)
    fc, ac = _base_fig("typst")
    ac.text(0.5, 0.6, "hello //finish", ha="center", va="center", fontsize=14)
    ac.text(
        0.5,
        0.4,
        "italic //finish",
        ha="center",
        va="center",
        fontsize=14,
        fontstyle="italic",
    )
    pdf_c = fc.to_pdf()
    assert pdf_c.startswith(b"%PDF-")
    if _has_pdftotext():
        txt_c = _extract_pdf_text(pdf_c, tmp_path, "comment.pdf")
        assert "hello" in txt_c
        assert "italic" in txt_c
        assert "finish" not in txt_c


@pytest.mark.skipif(not _has_typst(), reason="typst CLI not installed")
def test_blocker5_late_rc_context_syncs_mode_and_preamble_and_restores(tmp_path: Path):
    f, a = _base_fig()
    assert f.text_mode == "mathtext"
    assert f.typst_preamble is None

    with plt.rc.context(
        {
            "text.usetypst": True,
            "text.typst.preamble": "#let mylabel = [HELLO]",
        }
    ):
        a.text(0.5, 0.5, "#mylabel", ha="center", va="center", fontsize=16)
        pdf = f.to_pdf()
        assert pdf.startswith(b"%PDF-")
        if _has_pdftotext():
            txt = _extract_pdf_text(pdf, tmp_path, "late_rc.pdf")
            assert "HELLO" in txt
            assert "#mylabel" not in txt

    # Original figure spec state must be restored after exiting rc.context
    assert f.text_mode == "mathtext"
    assert f.typst_preamble is None


def test_blocker6_figure_subplots_preserves_mutated_mode_and_cleared_preamble():
    f = plt.figure(text_mode="plain", typst_preamble="#let var = 1")
    f.format(text_mode="typst")
    f.typst_preamble = None
    f.subplots(1, 2)
    assert f.text_mode == "typst"
    assert f.typst_preamble is None

    # Also verify even when rc["text.typst.preamble"] is set, deliberately cleared preamble stays None
    with plt.rc.context({"text.typst.preamble": "#let from_rc = 2"}):
        f2 = plt.figure(text_mode="typst", typst_preamble="#let init = 1")
        f2.typst_preamble = None
        f2.subplots(1, 2)
        assert f2.text_mode == "typst"
        assert f2.typst_preamble is None


@pytest.mark.skipif(not _has_typst(), reason="typst CLI not installed")
def test_polish1_plain_mode_typst_is_true_verbatim_no_smart_punctuation(tmp_path: Path):
    sample = "Quotes \"hi\" 'ok' -- --- ..."
    f, a = _base_fig("plain")
    a.text(0.5, 0.5, sample, ha="center", va="center", fontsize=14)
    pdf = f.to_pdf(backend="typst")
    assert pdf.startswith(b"%PDF-")
    if _has_pdftotext():
        txt = _extract_pdf_text(pdf, tmp_path, "verbatim_plain.pdf")
        assert '"hi"' in txt, f"straight double quotes were mangled: {txt!r}"
        assert "'ok'" in txt, f"straight single quotes were mangled: {txt!r}"
        assert "--" in txt and "---" in txt and "..." in txt, (
            f"dashes/ellipsis were mangled: {txt!r}"
        )


@pytest.mark.skipif(not _has_typst(), reason="typst CLI not installed")
def test_polish2_to_rgba_on_typst_figure_renders_typst_markup():
    f, a = _base_fig("typst")
    a.text(0.5, 0.5, "#text(fill: red)[Red]", ha="center", va="center", fontsize=24)
    arr = f.to_rgba(dpi=120)
    assert arr.ndim == 3 and arr.shape[2] == 4 and arr.dtype == np.uint8
    red = (arr[:, :, 0] > 170) & (arr[:, :, 1] < 80) & (arr[:, :, 2] < 80)
    assert int(red.sum()) > 100, (
        "to_rgba on Typst figure must render real red Typst text"
    )


@pytest.mark.skipif(not _has_typst(), reason="typst CLI not installed")
def test_round2_nested_rc_context_preserves_captured_preamble(tmp_path: Path):
    with plt.rc.context(
        {
            "text.usetypst": True,
            "text.typst.preamble": "#let mylabel = [HELLO]",
        }
    ):
        f, a = _base_fig()
        a.text(0.5, 0.5, "#mylabel", ha="center", va="center", fontsize=16)

    assert f.text_mode == "typst"
    assert f.typst_preamble == "#let mylabel = [HELLO]"

    # Export outside context still has captured preamble
    pdf_out = f.to_pdf()
    assert pdf_out.startswith(b"%PDF-")
    if _has_pdftotext():
        txt_out = _extract_pdf_text(pdf_out, tmp_path, "nested_out.pdf")
        assert "HELLO" in txt_out and "#mylabel" not in txt_out

    # Export inside a nested rc.context with empty text.typst.preamble MUST NOT wipe it!
    with plt.rc.context({"text.usetypst": True}):
        assert plt.rc["text.typst.preamble"] == ""
        pdf_nested = f.to_pdf()
        assert pdf_nested.startswith(b"%PDF-")
        if _has_pdftotext():
            txt_nested = _extract_pdf_text(pdf_nested, tmp_path, "nested_in.pdf")
            assert "HELLO" in txt_nested and "#mylabel" not in txt_nested

    assert f.typst_preamble == "#let mylabel = [HELLO]"


def _rasterize_svg_rgba(svg_str: str, tmp_path: Path, name: str) -> np.ndarray | None:
    if shutil.which("rsvg-convert") is None:
        return None
    svg_path = tmp_path / f"{name}.svg"
    png_path = tmp_path / f"{name}.png"
    svg_path.write_text(svg_str, encoding="utf-8")
    subprocess.run(
        [
            "rsvg-convert",
            "--dpi-x",
            "144",
            "--dpi-y",
            "144",
            "-o",
            str(png_path),
            str(svg_path),
        ],
        check=True,
    )
    return _decode_png_rgba(png_path.read_bytes())


def _rasterize_pdf_rgba(
    pdf_bytes: bytes, tmp_path: Path, name: str
) -> np.ndarray | None:
    if shutil.which("pdftoppm") is None:
        return None
    pdf_path = tmp_path / f"{name}.pdf"
    prefix = tmp_path / name
    pdf_path.write_bytes(pdf_bytes)
    subprocess.run(
        ["pdftoppm", "-png", "-r", "144", "-singlefile", str(pdf_path), str(prefix)],
        check=True,
    )
    return _decode_png_rgba((tmp_path / f"{name}.png").read_bytes())


@pytest.mark.parametrize(
    "props",
    [
        dict(arrowstyle="->"),
        dict(arrowstyle="-|>", connectionstyle="arc3,rad=.1"),
    ],
)
def test_round2_typst_figure_explicit_native_fallbacks_align_text_box_and_arrows(
    props: dict, tmp_path: Path
):
    label = "#text(fill: red)[*Force* ($x$)]"
    f, a = _base_fig("typst")
    a.annotate(
        label,
        xy=(0.94, 0.5),
        xytext=(0.38, 0.5),
        ha="center",
        va="center",
        color="red",
        fontsize=13,
        bbox=_BLUE_BOX,
        arrowprops=dict(**props, color="black", lw=1),
    )

    def _assert_aligned(rgba: np.ndarray, tag: str) -> tuple[int, int]:
        red = (rgba[:, :, 0] > 170) & (rgba[:, :, 1] < 90) & (rgba[:, :, 2] < 90)
        blue = (rgba[:, :, 2] > 170) & (rgba[:, :, 0] < 90) & (rgba[:, :, 1] < 90)
        black = (rgba[:, :, 0] < 60) & (rgba[:, :, 1] < 60) & (rgba[:, :, 2] < 60)
        rx0, rx1, ry0, ry1 = _pixel_bbox(red)
        bx0, bx1, by0, by1 = _pixel_bbox(blue)
        kx0, kx1, _, _ = _pixel_bbox(black)
        assert (
            rx0 >= bx0 - 2 and rx1 <= bx1 + 2 and ry0 >= by0 - 2 and ry1 <= by1 + 2
        ), (
            f"{tag} ({props}): red=({rx0}..{rx1},{ry0}..{ry1}) escaped blue=({bx0}..{bx1},{by0}..{by1})"
        )
        gap = kx0 - bx1
        assert -2 <= gap <= 20, (
            f"{tag} ({props}): arrow shaft start kx0={kx0} vs blue right bx1={bx1} (gap={gap})"
        )
        assert kx1 > bx1 + 40
        return bx0, bx1

    # 1. CPU native fallback
    bx0_cpu, bx1_cpu = _assert_aligned(
        _decode_png_rgba(f.to_png(144, backend="cpu")), "cpu"
    )
    assert f.text_mode == "typst"

    # 2. WGPU native fallback
    bx0_gpu, bx1_gpu = _assert_aligned(
        _decode_png_rgba(f.to_png(144, backend="wgpu")), "wgpu"
    )
    assert f.text_mode == "typst"

    # 3. Native SVG fallback
    svg_str = f.to_svg(backend="svg")
    assert f.text_mode == "typst"
    assert f">{label}</text>" in svg_str
    rgba_svg = _rasterize_svg_rgba(svg_str, tmp_path, "fallback_svg")
    if rgba_svg is not None:
        _assert_aligned(rgba_svg, "svg")

    # 4. Native PDF fallback
    pdf_bytes = f.to_pdf(backend="pdf")
    assert f.text_mode == "typst"
    assert pdf_bytes.startswith(b"%PDF-")
    if _has_pdftotext():
        txt_pdf = _extract_pdf_text(pdf_bytes, tmp_path, "fallback_pdf_txt.pdf")
        assert label in txt_pdf, (
            f"native PDF fallback mangled literal Typst source: {txt_pdf!r}"
        )
    rgba_pdf = _rasterize_pdf_rgba(pdf_bytes, tmp_path, "fallback_pdf")
    if rgba_pdf is not None:
        _assert_aligned(rgba_pdf, "pdf")

    # 5. Compiled Typst export AFTER native fallbacks STILL produces tight compiled box & arrow!
    if _has_typst():
        bx0_typ, bx1_typ = _assert_aligned(
            _decode_png_rgba(f.to_png(144, backend="typst")), "typst"
        )
        assert f.text_mode == "typst"
        # Native fallback box (full source string) must be substantially wider than compiled Typst box
        assert (bx1_cpu - bx0_cpu) > (bx1_typ - bx0_typ) + 80
        assert (bx1_gpu - bx0_gpu) > (bx1_typ - bx0_typ) + 80
