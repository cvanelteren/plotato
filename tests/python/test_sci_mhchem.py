"""Tests for mhchem ``\\ce{...}`` chemical formulas, ions, isotopes, reaction arrows,
and phase states across Python helpers and SVG, PDF, WGPU PNG, and Typst backends.
"""

from __future__ import annotations

import io
import shutil
import struct
import xml.etree.ElementTree as ET
import zlib
from pathlib import Path

import numpy as np
import plotato as plt
import pytest
from plotato import Figure
from plotato.chem import ce, format_chem

_CIRCULAR_DOTS = ("\u00b7", "\u2022", "\u25cf")


def _assert_no_circular_dots(text: str) -> None:
    for dot in _CIRCULAR_DOTS:
        assert dot not in text, f"unexpected circular dot {dot!r} in {text!r}"


def _assert_valid_svg(svg: str) -> ET.Element:
    assert isinstance(svg, str)
    assert "<svg" in svg and "</svg>" in svg
    start = svg.index("<svg")
    root = ET.fromstring(svg[start:])
    assert root.tag.endswith("svg")
    return root


def _assert_valid_pdf(pdf_bytes: bytes, min_bytes: int = 1024) -> None:
    assert isinstance(pdf_bytes, (bytes, bytearray))
    assert len(pdf_bytes) > min_bytes, f"PDF too small: {len(pdf_bytes)} bytes"
    assert pdf_bytes.startswith(b"%PDF-"), "PDF missing %PDF- header"
    assert b"%%EOF" in pdf_bytes[-64:], "PDF missing %%EOF trailer"


def _decode_png_rgba(png_bytes: bytes) -> np.ndarray:
    """Validate PNG signature/IHDR and decode to an ``(H, W, 4)`` uint8 array."""
    assert isinstance(png_bytes, (bytes, bytearray))
    assert len(png_bytes) > 200
    assert png_bytes[:8] == b"\x89PNG\r\n\x1a\n"
    ihdr_len = struct.unpack(">I", png_bytes[8:12])[0]
    assert ihdr_len == 13
    assert png_bytes[12:16] == b"IHDR"
    width, height, bit_depth, color_type = struct.unpack(">IIBB", png_bytes[16:26])
    assert width > 0 and height > 0
    assert bit_depth == 8

    try:
        from PIL import Image

        with Image.open(io.BytesIO(png_bytes)) as im:
            rgba = np.asarray(im.convert("RGBA"), dtype=np.uint8)
            assert rgba.shape == (height, width, 4)
            return rgba
    except ImportError:
        assert color_type == 6
        idat_parts = []
        pos = 8
        while pos < len(png_bytes):
            chunk_len = struct.unpack(">I", png_bytes[pos : pos + 4])[0]
            chunk_type = png_bytes[pos + 4 : pos + 8]
            chunk_data = png_bytes[pos + 8 : pos + 8 + chunk_len]
            pos += 12 + chunk_len
            if chunk_type == b"IDAT":
                idat_parts.append(chunk_data)
        raw = zlib.decompress(b"".join(idat_parts))
        stride = width * 4 + 1
        arr = np.frombuffer(raw, dtype=np.uint8).reshape(height, stride)
        return arr[:, 1:].reshape(height, width, 4)


def _extract_svg_text_content(svg: str) -> str:
    root = _assert_valid_svg(svg)
    parts: list[str] = []
    for elem in root.iter():
        if elem.tag.endswith("text") or elem.tag.endswith("tspan"):
            if elem.text:
                parts.append(elem.text)
            if elem.tail:
                parts.append(elem.tail)
    return "\n".join(parts)


# ============================================================================
# 1. Python Helpers (ce, format_chem) & mhchem Syntax Coverage
# ============================================================================


def test_ce_formulas_stoichiometry_hydrates_and_bonds() -> None:
    assert plt.ce is ce
    assert ce("H2O") == "H₂O"
    assert ce("CO2") == "CO₂"
    assert ce("H2SO4") == "H₂SO₄"
    assert ce("Ca(OH)2") == "Ca(OH)₂"
    assert ce("Fe2(SO4)3") == "Fe₂(SO₄)₃"
    assert ce("(NH4)2Cr2O7") == "(NH₄)₂Cr₂O₇"
    assert ce("K4[Fe(CN)6]") == "K₄[Fe(CN)₆]"
    assert ce("[Cu(NH3)4]SO4") == "[Cu(NH₃)₄]SO₄"
    assert ce(r"\ce{H2SO4}") == "H₂SO₄"

    # Stoichiometric coefficients (integer, fraction, decimal)
    assert ce("2 H2 + O2 -> 2 H2O") == "2 H₂ + O₂ → 2 H₂O"
    assert ce("H2 + 1/2 O2 -> H2O") == "H₂ + 1/2 O₂ → H₂O"
    assert ce("0.5 O2 + H2 -> H2O") == "0.5 O₂ + H₂ → H₂O"

    # Hydrates, adducts, and radicals use U+22C5 dot operator, never circular dots
    for expr, expected in [
        ("CuSO4 * 5 H2O", "CuSO₄ ⋅ 5 H₂O"),
        ("CuSO4.5H2O", "CuSO₄⋅5H₂O"),
        (r"FeSO4 \cdot 7 H2O", "FeSO₄ ⋅ 7 H₂O"),
        (r"Cl2 ->[h\nu] 2 Cl.", "Cl₂ →[hν] 2 Cl⋅"),
        (".OH", "⋅OH"),
    ]:
        out = ce(expr)
        assert out == expected
        _assert_no_circular_dots(out)

    # Even if circular dots appear in input, output normalizes them to U+22C5
    for dot in _CIRCULAR_DOTS:
        normalized = ce(f"CuSO4 {dot} 5 H2O")
        assert normalized == "CuSO₄ ⋅ 5 H₂O"
        _assert_no_circular_dots(normalized)

    # Organic single/double/triple bonds and \bond{...}
    assert ce("CH3-CH2-OH") == "CH₃-CH₂-OH"
    assert ce("CH2=CH2") == "CH₂=CH₂"
    assert ce("HC#CH") == "HC≡CH"
    assert ce(r"H3C\bond{-}CH\bond{=}CH\bond{#}CH") == "H₃C-CH=CH≡CH"


def test_ce_ions_isotopes_reaction_arrows_and_phase_states() -> None:
    # Ions (implicit and explicit charges, complex ions, zwitterions)
    assert ce("H+") == "H⁺"
    assert ce("OH-") == "OH⁻"
    assert ce("e-") == "e⁻"
    assert ce("NH4+") == "NH₄⁺"
    assert ce("H3O+") == "H₃O⁺"
    assert ce("Fe^3+") == "Fe³⁺"
    assert ce("Fe^{3+}") == "Fe³⁺"
    assert ce("SO4^2-") == "SO₄²⁻"
    assert ce("SO4^{2-}") == "SO₄²⁻"
    assert ce("[Fe(CN)6]^4-") == "[Fe(CN)₆]⁴⁻"
    assert ce("[Ag(NH3)2]+") == "[Ag(NH₃)₂]⁺"
    assert ce("M^{n+}") == "Mⁿ⁺"
    assert ce("H3N+-CH2-COO-") == "H₃N⁺-CH₂-COO⁻"
    assert ce("OH-->H2O") == "OH⁻ → H₂O"
    assert ce("SO4^2-->SO2") == "SO₄²⁻ → SO₂"

    # Isotopes and nuclear reactions
    assert ce("^14C") == "¹⁴C"
    assert ce("^2H") == "²H"
    assert ce("^{235}_{92}U") == "²³⁵₉₂U"
    assert ce("^235_92U") == "²³⁵₉₂U"
    assert ce("{}^{238}_{92}U") == "²³⁸₉₂U"
    assert (
        ce("^{235}_{92}U + ^{1}_{0}n -> ^{141}_{56}Ba + ^{92}_{36}Kr + 3 ^{1}_{0}n")
        == "²³⁵₉₂U + ¹₀n → ¹⁴¹₅₆Ba + ⁹²₃₆Kr + 3 ¹₀n"
    )
    assert (
        ce(r"^{14}_{6}C -> ^{14}_{7}N + ^{0}_{-1}e + \bar{\nu}_e")
        == "¹⁴₆C → ¹⁴₇N + ⁰₋₁e + ν\u0304ₑ"
    )
    assert ce(r"^{99m}_{43}Tc -> ^{99}_{43}Tc + \gamma") == "⁹⁹ᵐ₄₃Tc → ⁹⁹₄₃Tc + γ"

    # Reaction arrows and [above][below] annotations
    assert ce("A -> B") == "A → B"
    assert ce("A <- B") == "A ← B"
    assert ce("A <=> B") == "A ⇌ B"
    assert ce("A <=>> B") == "A ⇌ B"
    assert ce("A <<=> B") == "A ⇌ B"
    assert ce("A <-> B") == "A ↔ B"
    assert ce(r"A ->[cat][\Delta] B") == "A →[cat / Δ] B"
    assert ce(r"CaCO3(s) ->[\Delta] CaO(s) + CO2(g)") == "CaCO₃(s) →[Δ] CaO(s) + CO₂(g)"
    assert (
        ce(r"CH3COOH + CH3OH <=>[H2SO4][\Delta] CH3COOCH3 + H2O")
        == "CH₃COOH + CH₃OH ⇌[H₂SO₄ / Δ] CH₃COOCH₃ + H₂O"
    )
    assert ce(r"A ->[][h\nu] B") == "A →[hν] B"
    assert ce(r"A ->[$\Delta$][h$\nu$] B") == "A →[Δ / hν] B"

    # Phase states kept upright
    assert ce("NaCl(s) ->[H2O] Na+(aq) + Cl-(aq)") == "NaCl(s) →[H₂O] Na⁺(aq) + Cl⁻(aq)"
    assert ce("H2O(s) <=> H2O(l) <=> H2O(g)") == "H₂O(s) ⇌ H₂O(l) ⇌ H₂O(g)"
    assert ce("CO(g) + *(ads) <=> CO(ads)") == "CO(g) + ⋅(ads) ⇌ CO(ads)"
    assert (
        ce("C12H22O11(cr) ->[H2O] C12H22O11(sol)")
        == "C₁₂H₂₂O₁₁(cr) →[H₂O] C₁₂H₂₂O₁₁(sol)"
    )


def test_format_chem_mixed_text_math_and_edge_cases() -> None:
    assert format_chem("Plain title") == "Plain title"
    assert format_chem(r"\center{H2O}") == r"\center{H2O}"
    assert (
        format_chem(r"Haber process: \ce{N2(g) + 3 H2(g) <=> 2 NH3(g)}")
        == "Haber process: N₂(g) + 3 H₂(g) ⇌ 2 NH₃(g)"
    )
    assert format_chem(r"pH = $-\log[\ce{H+}]$") == r"pH = $-\log[H⁺]$"
    assert (
        format_chem(r"$K_a = \frac{[\ce{H+}][\ce{CH3COO-}]}{[\ce{CH3COOH}]}$")
        == r"$K_a = \frac{[H⁺][CH₃COO⁻]}{[CH₃COOH]}$"
    )
    assert format_chem(r"$$\ce{2 H2 + O2 -> 2 H2O}$$") == "$$2 H₂ + O₂ → 2 H₂O$$"
    assert (
        format_chem(r"Concentration ($[\ce{Fe^3+}]$, mmol L$^{-1}$)")
        == r"Concentration ($[Fe³⁺]$, mmol L$^{-1}$)"
    )

    # Escaped sequences and malformed / unclosed inputs must not panic or corrupt
    assert format_chem("") == ""
    assert ce("   ") == ""
    assert format_chem(r"\ce{}") == ""
    assert format_chem(r"\ce{H2O") == r"\ce{H2O"
    assert format_chem(r"\ce{Fe^{3+") == r"\ce{Fe^{3+"
    assert format_chem(r"\ce H2O") == r"\ce H2O"
    assert format_chem(r"\\ce{H2O}") == r"\\ce{H2O}"
    assert format_chem(r"Cost \$5 for \ce{H2O}") == r"Cost \$5 for H₂O"

    with pytest.raises(TypeError):
        ce(123)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        format_chem(None)  # type: ignore[arg-type]


# ============================================================================
# 2. Multi-Backend Rendering: SVG, PDF, WGPU PNG, and Typst
# ============================================================================


def _build_mhchem_showcase_figure(*, include_chem_text: bool = True) -> plt.Figure:
    """Build a 2-panel figure exercising formulas, ions, isotopes, arrows, and phases."""
    fig, axs = plt.subplots(1, 2, figsize=(10.5, 4.4))

    t = np.linspace(0.0, 10.0, 60)
    y_reactant = np.exp(-0.3 * t)
    y_product = 1.0 - y_reactant

    if include_chem_text:
        fig.format(
            suptitle=r"Kinetics & Nuclear Decay: \ce{2 H2(g) + O2(g) -> 2 H2O(l)}"
        )
        axs[0].plot(
            t, y_reactant, color="#1d4ed8", label=r"\ce{Fe^3+(aq)} + \ce{SO4^2-(aq)}"
        )
        axs[0].plot(t, y_product, color="#dc2626", label=r"\ce{CuSO4 * 5 H2O(s)}")
        axs[0].legend(loc="ur")
        axs[0].format(
            title=r"Haber: \ce{N2(g) + 3 H2(g) <=> 2 NH3(g)}",
            xlabel=r"Time ($t$, s)",
            ylabel=r"Concentration ($[\ce{H3O+}]$, mmol L$^{-1}$)",
        )
        axs[0].text(
            0.4,
            0.48,
            r"\ce{CaCO3(s) ->[\Delta] CaO(s) + CO2(g)}",
            fontsize=8.5,
        )
        axs[0].text(
            0.4,
            0.34,
            r"\ce{CH3COOH + CH3OH <=>[H2SO4][\Delta] CH3COOCH3 + H2O}",
            fontsize=8.0,
        )
        axs[0].text(
            0.4,
            0.20,
            r"\ce{O=N-O- <-> ^-O-N=O} | \ce{NH3(g) <- NH4+(aq)}",
            fontsize=8.0,
        )

        axs[1].plot(
            t, np.exp(-0.18 * t), color="#0f766e", label=r"\ce{^{235}_{92}U} (fission)"
        )
        axs[1].plot(
            t, 1.0 - np.exp(-0.18 * t), color="#7c3aed", label=r"\ce{^{14}_{6}C} (beta)"
        )
        axs[1].legend(loc="cr")
        axs[1].format(
            title=r"Isotopes & Phases: \ce{H2O(s) <=> H2O(l) <=> H2O(g)}",
            xlabel=r"Half-life ($t_{1/2}$, yr)",
            ylabel=r"Activity ($A$, Bq)",
        )
        axs[1].text(
            0.4,
            0.84,
            r"\ce{^{235}_{92}U + ^{1}_{0}n -> ^{141}_{56}Ba + ^{92}_{36}Kr + 3 ^{1}_{0}n}",
            fontsize=8.0,
        )
        axs[1].text(
            0.4,
            0.70,
            r"\ce{C12H22O11(cr) ->[H2O] C12H22O11(sol)} | \ce{CO(ads)}",
            fontsize=8.0,
        )
    else:
        axs[0].plot(t, y_reactant, color="#1d4ed8")
        axs[0].plot(t, y_product, color="#dc2626")
        axs[1].plot(t, np.exp(-0.18 * t), color="#0f766e")
        axs[1].plot(t, 1.0 - np.exp(-0.18 * t), color="#7c3aed")

    return fig


def test_mhchem_svg_pdf_and_wgpu_png_rendering(tmp_path: Path) -> None:
    fig = _build_mhchem_showcase_figure(include_chem_text=True)
    baseline = _build_mhchem_showcase_figure(include_chem_text=False)

    # 1. SVG backend: expands all \ce{...} blocks cleanly
    svg = fig.to_svg()
    svg_text = _extract_svg_text_content(svg)
    assert "\\ce" not in svg_text
    _assert_no_circular_dots(svg_text)

    expected_snippets = [
        "2 H₂(g) + O₂(g) → 2 H₂O(l)",
        "Fe³⁺(aq)",
        "SO₄²⁻(aq)",
        "CuSO₄ ⋅ 5 H₂O(s)",
        "N₂(g) + 3 H₂(g) ⇌ 2 NH₃(g)",
        "[H₃O⁺]",
        "CaCO₃(s) →[Δ] CaO(s) + CO₂(g)",
        "CH₃COOH + CH₃OH ⇌[H₂SO₄ / Δ] CH₃COOCH₃ + H₂O",
        "O=N-O⁻ ↔ ⁻O-N=O",
        "NH₃(g) ← NH₄⁺(aq)",
        "²³⁵₉₂U",
        "¹⁴₆C",
        "H₂O(s) ⇌ H₂O(l) ⇌ H₂O(g)",
        "¹⁴¹₅₆Ba",
        "⁹²₃₆Kr",
        "C₁₂H₂₂O₁₁(cr) →[H₂O] C₁₂H₂₂O₁₁(sol)",
        "CO(ads)",
    ]
    for snippet in expected_snippets:
        assert snippet in svg_text, f"missing {snippet!r} in SVG text"

    # JSON round-trip preserves identical SVG rendering
    restored = Figure.from_json(fig.to_json())
    assert restored.to_svg() == svg

    # 2. PDF backend: valid PDF with significantly larger payload than unannotated baseline
    pdf_bytes = fig.to_pdf()
    pdf_baseline = baseline.to_pdf()
    _assert_valid_pdf(pdf_bytes, min_bytes=4000)
    assert len(pdf_bytes) > len(pdf_baseline) + 1000

    # 3. WGPU PNG backend: valid RGBA raster with substantial glyph pixels rendered
    png_bytes = fig.to_png(dpi=100.0, backend="wgpu")
    rgba = _decode_png_rgba(png_bytes)
    rgba_baseline = baseline.to_rgba(dpi=100.0, backend="wgpu")
    assert rgba.shape == rgba_baseline.shape
    assert rgba.shape[0] > 300 and rgba.shape[1] > 800
    assert float(np.std(rgba[:, :, :3])) > 8.0
    diff_pixels = int(np.sum(np.any(rgba != rgba_baseline, axis=2)))
    assert diff_pixels > 5000, (
        f"expected rendered mhchem text pixels, got diff={diff_pixels}"
    )

    # 4. File export via fig.save()
    svg_path = fig.save(tmp_path / "mhchem.svg")
    pdf_path = fig.save(tmp_path / "mhchem.pdf")
    png_path = fig.save(tmp_path / "mhchem.png", dpi=100.0, backend="wgpu")
    assert _extract_svg_text_content(svg_path.read_text(encoding="utf-8")) == svg_text
    _assert_valid_pdf(pdf_path.read_bytes(), min_bytes=4000)
    assert _decode_png_rgba(png_path.read_bytes()).shape == rgba.shape


def test_mhchem_typst_backend(tmp_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    x = np.linspace(0.0, 5.0, 40)

    # Pre-formatted via format_chem/ce (supports mixed Typst math & Unicode chemistry)
    # as well as raw \ce{...} outside $...$.
    ax.plot(x, np.exp(-0.4 * x), label=format_chem(r"\ce{Fe^3+(aq)} / \ce{SO4^2-(aq)}"))
    ax.plot(
        x,
        1.0 - np.exp(-0.4 * x),
        label=format_chem(r"\ce{^{235}_{92}U -> ^{141}_{56}Ba + ^{92}_{36}Kr}"),
    )
    ax.legend(loc="cr")
    ax.format(
        title=format_chem(r"Haber: \ce{N2(g) + 3 H2(g) <=> 2 NH3(g)}"),
        xlabel=format_chem(r"Time ($t$, s) | \ce{CaCO3(s) ->[\Delta] CaO(s) + CO2(g)}"),
        ylabel=format_chem(r"Concentration ($[\ce{H3O+}]$, mmol $\mathrm{L}^{-1}$)"),
    )
    ax.text(
        0.4, 0.72, format_chem(r"\ce{CuSO4 * 5 H2O(s)} | \ce{H2O(l)}"), fontsize=9.0
    )
    ax.text(0.4, 0.56, r"Raw macro: \ce{2 H+(aq) + 2 e- -> H2(g)}", fontsize=9.0)

    typst_src = fig.to_typst()
    assert isinstance(typst_src, str)
    assert "#set page(" in typst_src
    assert "#mp_label(" in typst_src
    _assert_no_circular_dots(typst_src)

    for expected in [
        "Fe³⁺(aq)",
        "SO₄²⁻(aq)",
        "²³⁵₉₂U → ¹⁴¹₅₆Ba + ⁹²₃₆Kr",
        "Haber: N₂(g) + 3 H₂(g) ⇌ 2 NH₃(g)",
        "CaCO₃(s) →",
        "CuSO₄ ⋅ 5 H₂O(s)",
        "H₂O(l)",
        "H₃O⁺",
    ]:
        assert expected in typst_src, f"missing {expected!r} in Typst output"

    typ_path = fig.save(tmp_path / "mhchem.typ")
    assert typ_path.read_text(encoding="utf-8") == typst_src

    if shutil.which("typst") is None:
        return

    pdf_bytes = fig.to_pdf(backend="typst")
    _assert_valid_pdf(pdf_bytes, min_bytes=2000)

    svg_str = fig.to_svg(backend="typst")
    _assert_valid_svg(svg_str)

    png_bytes = fig.to_png(dpi=100.0, backend="typst")
    rgba = _decode_png_rgba(png_bytes)
    assert float(np.std(rgba[:, :, :3])) > 8.0
    assert int(np.sum(np.any(rgba[:, :, :3] < 245, axis=2))) > 1500
