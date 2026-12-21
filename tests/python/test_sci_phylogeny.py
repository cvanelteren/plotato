"""Tests for Newick parsing and phylogenetic tree visualization across SVG, PDF, and PNG."""

from __future__ import annotations

import io
import json
import struct
import xml.etree.ElementTree as ET
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import plotato as plt
import pytest
from plotato.bio import (
    align_tip_matrix,
    align_tip_values,
    parse_newick,
    phylo_tree,
)


def _assert_valid_svg(svg: str) -> ET.Element:
    assert isinstance(svg, str)
    assert "<svg " in svg
    root = ET.fromstring(svg)
    assert root.tag.endswith("svg")
    return root


def _assert_valid_pdf(pdf: bytes, min_bytes: int = 1024) -> None:
    assert isinstance(pdf, bytes)
    assert len(pdf) > min_bytes, f"PDF too small: {len(pdf)} bytes"
    assert pdf.startswith(b"%PDF-"), "PDF missing %PDF- header"
    assert b"%%EOF" in pdf[-64:], "PDF missing %%EOF trailer"


def _decode_png_rgba(png_bytes: bytes) -> np.ndarray:
    """Validate PNG signature/IHDR and decode to an (H, W, 4) uint8 array."""
    assert isinstance(png_bytes, bytes)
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
            elif chunk_type == b"IEND":
                break
        raw = zlib.decompress(b"".join(idat_parts))
        stride = 1 + width * 4
        assert len(raw) == height * stride
        arr = np.frombuffer(raw, dtype=np.uint8).reshape(height, stride)[:, 1:]
        return arr.reshape(height, width, 4)


def _assert_nonempty_png(png_bytes: bytes) -> None:
    rgba = _decode_png_rgba(png_bytes)
    # Rendered tree must have visual variation (not a blank uniform canvas).
    assert rgba[:, :, :3].std() > 1.0


def test_parse_newick_nested_polytomy_support_quotes_and_path(tmp_path: Path) -> None:
    nwk = (
        "  [sample tree]\n"
        "  ((Human:0.12, Chimp:0.10)98:0.08,\n"
        "   (Gorilla:1.4e-1, 'Pongo ''pygmaeus''':0.25)0.92:0.05,\n"
        "   (\"Mouse\":0.30, Rat:0.28, 42:0.35)CladeRodent:0.11)'95';\n"
    )
    tree = parse_newick(nwk)
    assert tree["leaf_count"] == 7
    assert len(tree["leaf_ids"]) == 7

    by_name = {node["name"]: node for node in tree["nodes"] if node["name"] is not None}
    assert "Human" in by_name
    assert "Pongo 'pygmaeus'" in by_name
    assert "Mouse" in by_name
    assert by_name["Human"]["is_leaf"] is True
    assert by_name["Human"]["branch_length"] == pytest.approx(0.12)
    assert by_name["Gorilla"]["branch_length"] == pytest.approx(0.14)

    # Numeric leaf stays a leaf name rather than support.
    assert by_name["42"]["is_leaf"] is True
    assert by_name["42"]["support"] is None

    # Numeric unquoted internal labels become support values (percentage or posterior).
    human_parent = tree["nodes"][by_name["Human"]["parent"]]
    assert human_parent["support"] == pytest.approx(98.0)
    assert human_parent["branch_length"] == pytest.approx(0.08)

    gorilla_parent = tree["nodes"][by_name["Gorilla"]["parent"]]
    assert gorilla_parent["support"] == pytest.approx(0.92)

    # Polytomy internal node keeps explicit name without support.
    rodent = by_name["CladeRodent"]
    assert rodent["is_leaf"] is False
    assert rodent["support"] is None
    assert len(rodent["children"]) == 3

    # Quoted numeric internal label on root stays an explicit name.
    root = tree["nodes"][tree["root"]]
    assert root["parent"] is None
    assert root["name"] == "95"
    assert root["support"] is None

    # Optional trailing semicolon and Path input both parse identically.
    no_semi = parse_newick("(Alpha:0.1, Beta:0.2)")
    assert no_semi["leaf_count"] == 2

    nwk_file = tmp_path / "sample.nwk"
    nwk_file.write_text(nwk, encoding="utf-8")
    from_file = parse_newick(nwk_file)
    assert from_file == tree


@pytest.mark.parametrize(
    "bad_newick",
    [
        "",
        "   \t\n ",
        ";",
        "();",
        "(A,B;",
        "(A,B));",
        "A,B;",
        "(A,,B);",
        "(A,);",
        "(,A);",
        "('unclosed:0.1,B:0.2);",
        '("unclosed:0.1,B:0.2);',
        "(A:abc,B:0.2);",
        "(A:,B:0.2);",
        "(A:NaN,B:0.2);",
        "(A:inf,B:0.2);",
        "(A:0.1:0.2,B:0.3);",
        "(A,B);(C,D);",
        "(A,B) [unclosed comment;",
    ],
)
def test_parse_newick_rejects_malformed_inputs(bad_newick: str) -> None:
    with pytest.raises(ValueError):
        parse_newick(bad_newick)


def test_parse_newick_rejects_invalid_type() -> None:
    with pytest.raises(TypeError):
        parse_newick(12345)  # type: ignore[arg-type]


def test_rectangular_tree_coords_scale_bar_ladderize_and_aligned_leaders() -> None:
    nwk = "((A:0.20, B:0.30)95:0.25, ((C:0.15, D:0.20)40:0.15, E:0.35)88:0.20);"

    fig, axs = plt.subplots(1, 2, figsize=(10.5, 4.2))
    coords_default = axs[0].phylo_tree(
        nwk,
        layout="rectangular",
        ladderize=True,
        min_support=70.0,
        show_scale_bar=True,
    )
    coords_aligned = phylo_tree(
        axs[1],
        nwk,
        layout="phylogram",
        ladderize=False,
        align_tip_labels=True,
        show_scale_bar=False,
        min_support=0.0,
    )

    assert set(coords_default.keys()) == {"A", "B", "C", "D", "E"}
    # Cumulative branch lengths determine tip x-coordinates.
    assert coords_default["A"][0] == pytest.approx(0.45)
    assert coords_default["B"][0] == pytest.approx(0.55)
    assert coords_default["C"][0] == pytest.approx(0.50)
    assert coords_default["D"][0] == pytest.approx(0.55)
    assert coords_default["E"][0] == pytest.approx(0.55)

    ys = sorted(round(y) for _, y in coords_default.values())
    assert ys == [0, 1, 2, 3, 4]

    # Non-ladderized preserves Newick top-to-bottom tip order.
    assert list(coords_aligned.keys()) == ["A", "B", "C", "D", "E"]
    # Ladderized swaps (C,D) subtree (2 leaves) vs E (1 leaf) so E precedes C, D.
    ladder_order = list(coords_default.keys())
    assert ladder_order.index("E") < ladder_order.index("C")

    spec = json.loads(fig.to_json())
    ax0_ann = [a["text"] for a in spec["axes"][0]["annotations"]]
    assert "95" in ax0_ann
    assert "88" in ax0_ann
    assert "40" not in ax0_ann

    ax1_ann = [a["text"] for a in spec["axes"][1]["annotations"]]
    assert "40" in ax1_ann

    # align_tip_labels=True emits dotted leader lines for shorter tips.
    dotted_lines = [
        s["Line"]
        for s in spec["axes"][1]["series"]
        if "Line" in s and s["Line"]["linestyle"] == "Dotted"
    ]
    assert len(dotted_lines) >= 2


def test_cladogram_layout_aligns_tips_and_aliases() -> None:
    nwk = "((A:0.05, (B:0.10, C:0.90)92:0.20)85:0.10, D:0.20);"
    fig, axs = plt.subplots(1, 2, figsize=(9.6, 4.0))

    tips_clado = axs[0].phylo_tree(nwk, layout="cladogram", ladderize=False)
    tips_alias = axs[1].phylo_tree(nwk, layout="clado", ladderize=False)

    assert list(tips_clado.keys()) == ["A", "B", "C", "D"]
    assert tips_clado == tips_alias

    xs = [x for x, _ in tips_clado.values()]
    assert all(x == pytest.approx(3.0) for x in xs)

    spec = json.loads(fig.to_json())
    ax0 = spec["axes"][0]
    assert ax0["config"]["grid_x"] is False
    assert ax0["config"]["grid_y"] is False
    assert ax0["config"]["xticks"] == []
    assert ax0["config"]["yticks"] == []
    assert ax0["config"]["spines"] == {
        "top": False,
        "right": False,
        "bottom": False,
        "left": False,
    }


def test_circular_layout_geometry_arcs_wedges_and_upright_labels() -> None:
    nwk = "((A:0.30, B:0.30)98:0.20, (C:0.25, D:0.35)91:0.20, (E:0.40, F:0.40)85:0.10);"
    fig, ax = plt.subplots(figsize=(5.6, 5.6))

    tips = ax.phylo_tree(
        nwk,
        layout="circular",
        align_tip_labels=True,
        circular_start_deg=90.0,
        circular_span_deg=330.0,
        circular_inner_radius=0.08,
        highlights=[(["A", "B"], "#e76f51", "Group 1")],
    )
    assert len(tips) == 6
    for tip, (x, y) in tips.items():
        r = float(np.hypot(x, y))
        assert 0.08 <= r <= 1.0 + 1e-9, f"tip {tip} radius {r} out of range"

    spec = json.loads(fig.to_json())
    ax0 = spec["axes"][0]
    assert ax0["config"]["aspect"] == pytest.approx(1.0)

    # Annular wedge Polygon patch for highlight + concentric arcs + dotted leaders.
    assert any("Polygon" in p for p in ax0["patches"])
    assert any("Line" in s and len(s["Line"]["x"]) >= 8 for s in ax0["series"])
    assert any(
        "Line" in s and s["Line"]["linestyle"] == "Dotted" for s in ax0["series"]
    )

    # All rotated annotations remain upright in [-90, 90] degrees.
    for ann in ax0["annotations"]:
        assert -90.0 <= ann["rotation_deg"] <= 90.0

    # Layout aliases ("radial", "fan", "polar") match "circular".
    for alias in ("radial", "fan", "polar"):
        _f2, ax2 = plt.subplots(figsize=(4.0, 4.0))
        alias_tips = ax2.phylo_tree(
            nwk,
            layout=alias,
            align_tip_labels=True,
            circular_start_deg=90.0,
            circular_span_deg=330.0,
            circular_inner_radius=0.08,
        )
        assert alias_tips == tips


def test_bootstrap_badges_thresholds_posteriors_and_styling() -> None:
    nwk = "((A:0.1, B:0.1)99:0.2, ((C:0.1, D:0.1)0.94:0.1, E:0.2)0.42:0.1)75;"

    # 1. min_support=None shows all finite support values including 0..1 posteriors.
    fig_all, ax_all = plt.subplots(figsize=(6.0, 4.0))
    ax_all.phylo_tree(
        nwk,
        min_support=None,
        support_fontsize=7.5,
        support_color="#1d4ed8",
    )
    spec_all = json.loads(fig_all.to_json())
    anns_all = {a["text"]: a for a in spec_all["axes"][0]["annotations"]}
    for expected in ("99", "0.94", "0.42", "75"):
        assert expected in anns_all
        assert anns_all[expected]["font_size"] == pytest.approx(7.5)
        assert anns_all[expected]["bbox_facecolor"] is not None

    # 2. min_support=0.8 filters out 0.42 while preserving 0.94, 75, and 99.
    fig_filt, ax_filt = plt.subplots(figsize=(6.0, 4.0))
    ax_filt.phylo_tree(nwk, min_support=0.8)
    texts_filt = [
        a["text"] for a in json.loads(fig_filt.to_json())["axes"][0]["annotations"]
    ]
    assert "99" in texts_filt
    assert "0.94" in texts_filt
    assert "75" in texts_filt
    assert "0.42" not in texts_filt

    # 3. show_support=False suppresses all support badges.
    fig_none, ax_none = plt.subplots(figsize=(6.0, 4.0))
    ax_none.phylo_tree(nwk, show_support=False, show_scale_bar=False)
    texts_none = [
        a["text"] for a in json.loads(fig_none.to_json())["axes"][0]["annotations"]
    ]
    assert sorted(texts_none) == ["A", "B", "C", "D", "E"]


def test_clade_highlights_all_input_forms_and_named_clades() -> None:
    nwk = "((Alpha:0.12, Beta:0.18)CladeA:0.15, (Gamma:0.20, Delta:0.22)CladeB:0.10);"

    # 1. Sequence of dicts + tuples, mixing named internal node and tip-list MRCA.
    fig1, ax1 = plt.subplots(figsize=(6.4, 4.0))
    ax1.phylo_tree(
        nwk,
        highlights=[
            {"node_name_or_tips": "CladeA", "color": "#2563eb", "label": "Alpha-Beta"},
            (["Gamma", "Delta"], "#16a34a", "Gamma-Delta"),
            (["NonExistentTip"], "#dc2626", "Ignored"),
        ],
        highlight_alpha=0.22,
    )
    spec1 = json.loads(fig1.to_json())
    rects1 = [p["Rect"] for p in spec1["axes"][0]["patches"] if "Rect" in p]
    assert len(rects1) == 2
    assert all(r["alpha"] == pytest.approx(0.22, abs=1e-4) for r in rects1)
    ann_texts1 = [a["text"] for a in spec1["axes"][0]["annotations"]]
    assert "Alpha-Beta" in ann_texts1
    assert "Gamma-Delta" in ann_texts1
    assert "Ignored" not in ann_texts1

    # 2. Mapping form {clade: (color, label)}.
    fig2, ax2 = plt.subplots(figsize=(6.4, 4.0))
    ax2.phylo_tree(
        nwk,
        highlights={
            "CladeA": ("C0", "Group I"),
            ("Gamma", "Delta"): {"color": (0.85, 0.37, 0.01), "label": "Group II"},
        },
    )
    spec2 = json.loads(fig2.to_json())
    assert len([p for p in spec2["axes"][0]["patches"] if "Rect" in p]) == 2
    ann_texts2 = [a["text"] for a in spec2["axes"][0]["annotations"]]
    assert "Group I" in ann_texts2
    assert "Group II" in ann_texts2

    # 3. Pandas DataFrame highlight specification.
    df_hl = pd.DataFrame(
        {
            "tips": ["CladeA", ["Gamma", "Delta"]],
            "color": ["#0ea5e9", "#f59e0b"],
            "label": ["DF Clade A", "DF Clade B"],
        }
    )
    fig3, ax3 = plt.subplots(figsize=(6.4, 4.0))
    ax3.phylo_tree(nwk, highlights=df_hl)
    spec3 = json.loads(fig3.to_json())
    assert len([p for p in spec3["axes"][0]["patches"] if "Rect" in p]) == 2
    ann_texts3 = [a["text"] for a in spec3["axes"][0]["annotations"]]
    assert "DF Clade A" in ann_texts3
    assert "DF Clade B" in ann_texts3


def test_phylo_tree_cross_backend_svg_pdf_png_and_savefig(tmp_path: Path) -> None:
    nwk = (
        "(((Human:0.10, Chimp:0.12)99:0.14, Gorilla:0.21)95:0.12,"
        " ((Mouse:0.24, Rat:0.22)92:0.16, Rabbit:0.35)84:0.08);"
    )
    highlights = [
        (["Human", "Chimp", "Gorilla"], "#2563eb", "Primates"),
        (["Mouse", "Rat"], "#d97706", "Murids"),
    ]

    for layout in ("rectangular", "cladogram", "circular"):
        fig, ax = plt.subplots(figsize=(6.2, 4.8))
        tips = ax.phylo_tree(
            nwk,
            layout=layout,
            min_support=50.0,
            highlights=highlights,
        )
        assert len(tips) == 6
        ax.set_title(f"Phylogenetic tree ({layout})")

        svg = fig.to_svg()
        _assert_valid_svg(svg)
        for tip_name in ("Human", "Chimp", "Gorilla", "Mouse", "Rat", "Rabbit"):
            assert tip_name in svg
        for badge in ("99", "95", "92", "84"):
            assert badge in svg
        if layout == "circular":
            # Circular clade labels are curved per character along the outer arc.
            spec_j = json.loads(fig.to_json())
            bold_chars = "".join(
                a["text"]
                for a in spec_j["axes"][0]["annotations"]
                if a.get("font_weight") == "Bold"
            )
            assert "Primates" in bold_chars
            assert "Murids" in bold_chars
        else:
            assert "Primates" in svg
            assert "Murids" in svg

        pdf = fig.to_pdf()
        _assert_valid_pdf(pdf)

        png_cpu = fig.to_png(dpi=96.0, backend="cpu")
        _assert_nonempty_png(png_cpu)

    # Verify savefig round-trip for SVG, PDF, and PNG on a dark-theme tree too.
    fig_dark, ax_dark = plt.subplots(figsize=(6.4, 4.6), theme="dark")
    ax_dark.phylo_tree(
        nwk,
        layout="circular",
        min_support=50.0,
        highlights=highlights,
        align_tip_labels=True,
    )
    for ext in ("svg", "pdf", "png"):
        out_path = tmp_path / f"phylo_dark.{ext}"
        fig_dark.savefig(out_path, dpi=96.0)
        assert out_path.exists() and out_path.stat().st_size > 200
    _assert_valid_svg((tmp_path / "phylo_dark.svg").read_text(encoding="utf-8"))
    _assert_valid_pdf((tmp_path / "phylo_dark.pdf").read_bytes())
    _assert_nonempty_png((tmp_path / "phylo_dark.png").read_bytes())


def test_single_leaf_edge_cases_and_validation() -> None:
    for layout in ("rectangular", "cladogram", "circular"):
        fig, ax = plt.subplots(figsize=(4.2, 3.2))
        tips = ax.phylo_tree("SoloTaxon;", layout=layout)
        assert list(tips.keys()) == ["SoloTaxon"]
        x, y = tips["SoloTaxon"]
        assert np.isfinite(x) and np.isfinite(y)
        _assert_valid_svg(fig.to_svg())
        _assert_valid_pdf(fig.to_pdf())
        _assert_nonempty_png(fig.to_png(dpi=80.0, backend="cpu"))

    _fig, ax = plt.subplots()
    with pytest.raises(ValueError):
        ax.phylo_tree("(A:0.1,B:0.2);", layout="invalid_layout")
    with pytest.raises(ValueError):
        ax.phylo_tree("(A:0.1,B:0.2);", branch_width=0.0)
    with pytest.raises(ValueError):
        ax.phylo_tree("(A:0.1,B:0.2);", branch_width=float("nan"))
    with pytest.raises(ValueError):
        ax.phylo_tree("(A:0.1,B:0.2);", highlight_alpha=float("nan"))
    with pytest.raises(ValueError):
        ax.phylo_tree("   ")
    with pytest.raises(TypeError):
        phylo_tree(object(), "(A:0.1,B:0.2);")


def test_tip_alignment_helpers_with_phylo_tree() -> None:
    nwk = "((Alpha:0.1, Beta:0.2)90:0.1, (Gamma:0.3, Delta:0.4)85:0.1);"
    fig, ax = plt.subplots(figsize=(6.0, 4.0))
    tips = ax.phylo_tree(nwk, layout="rectangular")

    # Align 1D Series out of order
    vals_series = pd.Series({"Delta": 4.0, "Alpha": 1.0, "Gamma": 3.0, "Beta": 2.0})
    ordered, xs, ys, aligned = align_tip_values(tips, vals_series)
    assert ordered == list(tips.keys())
    assert len(xs) == 4 and len(ys) == 4
    expected_map = {"Alpha": 1.0, "Beta": 2.0, "Gamma": 3.0, "Delta": 4.0}
    np.testing.assert_allclose(aligned, [expected_map[t] for t in ordered])

    # Align 2D DataFrame trait matrix
    df_mat = pd.DataFrame(
        {
            "tip": ["Gamma", "Alpha", "Delta", "Beta"],
            "trait_a": [30.0, 10.0, 40.0, 20.0],
            "trait_b": [3.0, 1.0, 4.0, 2.0],
        }
    )
    m_tips, _mx, _my, mat, cols = align_tip_matrix(tips, df_mat, tip_col="tip")
    assert m_tips == ordered
    assert cols == ["trait_a", "trait_b"]
    assert mat.shape == (4, 2)
    np.testing.assert_allclose(mat[:, 0], [expected_map[t] * 10.0 for t in ordered])
