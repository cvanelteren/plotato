"""Tests for binary/ternary phase-diagram tie-lines (lever rule) and Molecule2D rendering."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

import plotato as plt
from plotato.chem import molecule2d, tie_line


def _assert_all_backends(
    fig: plt.Figure, expected_svg_substrings: tuple[str, ...] = ()
) -> None:
    """Render a figure to SVG, PDF, and PNG and assert valid output."""
    svg = fig.to_svg()
    pdf = fig.to_pdf()
    png = fig.to_png(dpi=96.0, backend="cpu")

    assert "<svg" in svg and "</svg>" in svg
    for snippet in expected_svg_substrings:
        assert snippet in svg
    assert pdf.startswith(b"%PDF-")
    assert len(pdf) > 200
    assert png[:8] == b"\x89PNG\r\n\x1a\n"
    assert len(png) > 200


# ============================================================================
# 1. Binary Tie-Lines & Lever Rule
# ============================================================================


def test_binary_tie_line_lever_rule_and_input_variants() -> None:
    fig, axs = plt.subplots(1, 2, figsize=(10.0, 4.0))

    # Pair inputs with drop lines, overall callout, and custom phase names
    axs[0].plot([0.1, 0.2, 0.3], [800.0, 650.0, 500.0], color="#334155")
    axs[0].plot([0.9, 0.8, 0.7], [800.0, 650.0, 500.0], color="#334155")
    res = axs[0].tie_line(
        (0.20, 650.0),
        (0.80, 650.0),
        0.35,
        drop_y=450.0,
        overall_label="$x_0$",
        alpha_phase_name="L",
        beta_phase_name=r"\alpha",
        percent_decimals=1,
        label="650 K tie-line",
    )
    axs[0].format(
        title="Binary Isothermal Tie-Line",
        xlabel="Composition ($x$)",
        ylabel="Temperature ($T$, K)",
    )
    axs[0].legend(loc="ur")

    assert res["on_segment"] is True
    assert res["off_line_distance"] == pytest.approx(0.0, abs=1e-12)
    assert res["f_alpha"] == pytest.approx(0.75, abs=1e-12)
    assert res["f_beta"] == pytest.approx(0.25, abs=1e-12)
    assert res["f_alpha"] + res["f_beta"] == pytest.approx(1.0, abs=1e-14)
    assert res["alpha_xy"] == pytest.approx((0.20, 650.0))
    assert res["beta_xy"] == pytest.approx((0.80, 650.0))
    assert res["overall_xy"] == pytest.approx((0.35, 650.0))

    # Scalar p1/p2 + temperature, dict x0, and reversed endpoints (x_alpha > x_beta)
    res_rev = tie_line(
        axs[1],
        0.85,
        0.25,
        {"x": 0.40, "temperature": 700.0},
        temperature=700.0,
        bracket_offset=-0.07,
        lw=2.0,
        ls="--",
        fontsize=9.0,
    )
    axs[1].format(
        title="Reversed Binary Tie-Line",
        xlabel="Solute fraction ($x$)",
        ylabel="Temperature ($T$, K)",
    )

    assert res_rev["on_segment"] is True
    assert res_rev["f_alpha"] == pytest.approx((0.25 - 0.40) / (0.25 - 0.85), abs=1e-12)
    assert res_rev["f_beta"] == pytest.approx(1.0 - res_rev["f_alpha"], abs=1e-12)
    assert res_rev["f_alpha"] + res_rev["f_beta"] == pytest.approx(1.0, abs=1e-14)

    spec = json.loads(fig.to_json())
    ax0_ann = [a["text"] for a in spec["axes"][0]["annotations"]]
    assert any("75.0%" in t for t in ax0_ann)
    assert any("25.0%" in t for t in ax0_ann)
    assert "$x_0$" in ax0_ann

    ax0_scatter_markers = [
        s["Scatter"]["marker"] for s in spec["axes"][0]["series"] if "Scatter" in s
    ]
    assert ax0_scatter_markers == ["Circle", "Diamond"]

    _assert_all_backends(fig, ("75.0%", "25.0%", "650 K tie-line"))


def test_binary_tie_line_without_x0_and_outside_segment() -> None:
    fig, axs = plt.subplots(1, 2, figsize=(9.2, 3.8), theme="dark")

    # No overall composition: draws tie-line + endpoints only, returns None for lever fields
    res_none = axs[0].tie_line({"x": 0.15, "t": 520.0}, {"x": 0.75, "t": 520.0})
    assert res_none["f_alpha"] is None
    assert res_none["f_beta"] is None
    assert res_none["on_segment"] is None
    assert res_none["off_line_distance"] is None
    assert res_none["overall_xy"] is None
    assert res_none["alpha_xy"] == pytest.approx((0.15, 520.0))
    assert res_none["beta_xy"] == pytest.approx((0.75, 520.0))

    # Overall composition outside [x_alpha, x_beta] -> on_segment is False, no lever brackets
    res_out = axs[1].tie_line(
        np.array([0.30, 600.0]),
        np.array([0.70, 600.0]),
        np.array([0.85, 600.0]),
        lever_labels=True,
    )
    assert res_out["on_segment"] is False
    assert res_out["f_alpha"] < 0.0
    assert res_out["f_alpha"] + res_out["f_beta"] == pytest.approx(1.0, abs=1e-14)

    spec = json.loads(fig.to_json())
    assert spec["axes"][0]["annotations"] == []
    assert spec["axes"][1]["annotations"] == []
    # Endpoints only in ax0 -> only Circle scatter; ax1 -> Circle + Diamond
    assert [
        s["Scatter"]["marker"] for s in spec["axes"][0]["series"] if "Scatter" in s
    ] == ["Circle"]
    assert [
        s["Scatter"]["marker"] for s in spec["axes"][1]["series"] if "Scatter" in s
    ] == [
        "Circle",
        "Diamond",
    ]

    _assert_all_backends(fig)


# ============================================================================
# 2. Ternary Tie-Lines & Lever Rule
# ============================================================================


def test_ternary_tie_line_auto_detection_scale_invariance_and_backends() -> None:
    fig, axs = plt.subplots(
        1,
        2,
        figsize=(10.5, 4.4),
        proj="ternary",
        proj_kw={"scale": 100.0, "nticks": 5},
    )

    # Panel 0: percentage simplex (scale=100), collinear point: 0.65 * alpha + 0.35 * beta
    alpha = (10.0, 80.0, 10.0)
    beta = (50.0, 10.0, 40.0)
    overall = tuple(0.65 * a + 0.35 * b for a, b in zip(alpha, beta))

    res_pct = axs[0].tie_line(
        alpha,
        beta,
        overall,
        color="#1e293b",
        overall_color="#dc2626",
        overall_label="$M$",
        percent_decimals=1,
    )
    axs[0].format(
        tlabel="A (%)", llabel="B (%)", rlabel="C (%)", title="Ternary Lever Rule"
    )

    assert res_pct["on_segment"] is True
    assert res_pct["off_line_distance"] == pytest.approx(0.0, abs=1e-12)
    assert res_pct["f_alpha"] == pytest.approx(0.65, abs=1e-12)
    assert res_pct["f_beta"] == pytest.approx(0.35, abs=1e-12)
    assert res_pct["f_alpha"] + res_pct["f_beta"] == pytest.approx(1.0, abs=1e-14)

    # Panel 1: dict/array barycentric inputs and slight off-line perturbation
    res_dict = axs[1].tie_line(
        {"t": 0.10, "l": 0.80, "r": 0.10},
        {"a": 0.50, "b": 0.10, "c": 0.40},
        np.array([0.26, 0.54, 0.20]),
        ternary=True,
        ternary_scale=1.0,
        show_brackets=False,
    )
    axs[1].format(
        tlabel="A", llabel="B", rlabel="C", title="Ternary Off-Line Projection"
    )

    # Non-collinear perturbation violates mass balance, so collinearity gating sets on_segment=False
    assert res_dict["on_segment"] is False
    assert res_dict["off_line_distance"] > 0.0
    assert res_dict["f_alpha"] + res_dict["f_beta"] == pytest.approx(1.0, abs=1e-14)

    spec = json.loads(fig.to_json())
    ann0 = [a["text"] for a in spec["axes"][0]["annotations"]]
    assert any("65.0%" in t for t in ann0)
    assert any("35.0%" in t for t in ann0)
    assert "$M$" in ann0
    # show_brackets=False suppresses lever annotations on panel 1 (only ternary tick/axis annotations remain)
    ann1 = [a["text"] for a in spec["axes"][1]["annotations"]]
    assert not any("%" in t for t in ann1)
    assert not any("$f_" in t for t in ann1)

    _assert_all_backends(fig, ("65.0%", "35.0%", "Ternary Lever Rule"))


# ============================================================================
# 3. Molecule2D Presets & Placement Modes
# ============================================================================


@pytest.mark.parametrize(
    ("preset", "expected_title"),
    [
        ("benzene", "Benzene"),
        ("c6h6", "Benzene"),
        ("caffeine", "Caffeine"),
        ("aspirin", "Aspirin"),
        ("water", "Water"),
        ("h2o", "Water"),
    ],
)
def test_molecule2d_presets_direct_placement_and_backends(
    preset: str, expected_title: str
) -> None:
    fig, ax = plt.subplots(figsize=(3.6, 3.6))
    ret = ax.molecule2d(preset, show_title=True)
    assert ret is ax

    spec = json.loads(fig.to_json())
    ax_spec = spec["axes"][0]
    assert len(ax_spec["series"]) >= 2
    assert any(a["text"] == expected_title for a in ax_spec["annotations"])
    # Auto-configured skeletal axes should hide spines and ticks
    assert ax_spec["config"]["aspect"] == pytest.approx(1.0)
    assert ax_spec["config"]["spines"] == {
        "left": False,
        "right": False,
        "top": False,
        "bottom": False,
    }

    _assert_all_backends(fig, (expected_title,))


def test_molecule2d_databox_and_axes_inset_placements() -> None:
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    x = np.linspace(0.0, 10.0, 80)
    ax.plot(x, np.sin(x) + 2.0, color="#2563eb", label="Signal")
    ax.format(
        title="Spectroscopic Overlay with Molecular Structures",
        xlabel="Reaction coordinate ($q$)",
        ylabel="Signal intensity ($I$, a.u.)",
        xlim=(0.0, 10.0),
        ylim=(0.0, 5.0),
    )

    # 1. Data-coordinate bounding box with frame
    molecule2d(
        ax,
        "benzene",
        box=(0.8, 3.1, 2.4, 1.6),
        box_coords="data",
        box_facecolor="#f8fafc",
        box_edgecolor="#64748b",
        show_title=True,
    )

    # 2. Axes-fraction 1:1 inset
    ax.molecule2d(
        "caffeine",
        inset=(0.56, 0.54, 0.40, 0.40),
        box_facecolor="#ffffff",
        box_edgecolor="#94a3b8",
        show_title=True,
    )

    # 3. Axes-fraction box via box_coords="axes"
    ax.molecule2d(
        "water",
        box=(0.05, 0.08, 0.22, 0.22),
        box_coords="axes",
        show_title=True,
    )

    spec = json.loads(fig.to_json())
    ax_spec = spec["axes"][0]
    assert len(ax_spec["insets"]) == 2
    # DataBox backdrop uses lower-zorder FillBetween + closed border Line (no overlay Rect patch)
    assert not any("Rect" in p for p in ax_spec["patches"])
    assert any("FillBetween" in s for s in ax_spec["series"])
    assert any(a["text"] == "Benzene" for a in ax_spec["annotations"])
    inset_texts = [
        a["text"] for ins in ax_spec["insets"] for a in ins["axes"]["annotations"]
    ]
    assert "Caffeine" in inset_texts
    assert "Water" in inset_texts

    _assert_all_backends(fig, ("Benzene", "Caffeine", "Water"))


# ============================================================================
# 4. Molecule2D Custom Atoms, All Six Bond Orders & CPK Coloring
# ============================================================================


def test_molecule2d_custom_atoms_and_all_six_bond_orders() -> None:
    fig, axs = plt.subplots(1, 2, figsize=(9.6, 4.4))

    # Panel 0: All 6 bond orders + CPK heteroatoms + stereochemistry + charges/hydrogens
    atoms = [
        {"element": "C", "x": 0.0, "y": 0.0},
        {"element": "O", "x": 1.4, "y": 0.0, "explicit_hydrogens": 1},
        {"element": "N", "x": -1.4, "y": 0.0, "charge": 1},
        {"element": "S", "x": 0.0, "y": 1.4},
        {"element": "Cl", "x": 0.0, "y": -1.4},
        {"element": "P", "x": 2.8, "y": 0.0},
        {"element": "F", "x": -2.8, "y": 0.0},
    ]
    bonds = [
        (0, 1, "single"),
        (0, 2, 2),
        (2, 6, 3),
        (1, 5, 1.5),
        {"from": 0, "to": 3, "order": "wedge"},
        {"from": 0, "to": 4, "order": "dash"},
    ]
    axs[0].molecule2d(
        atoms,
        bonds,
        dash_count=6,
        name="Custom Stereocenter",
        show_title=True,
    )

    # Panel 1: Molecule dict + numpy bond array + color_bonds_by_atom + endocyclic double bond
    tri_dict = {
        "name": "Cyclopropenone-like",
        "atoms": [
            ("C", 0.0, 1.0),
            ("C", -0.9, -0.6),
            ("C", 0.9, -0.6),
            ("O", 0.0, 2.3),
        ],
        "bonds": np.array([[0, 1, 1], [1, 2, 2], [2, 0, 1], [0, 3, 2]]),
    }
    axs[1].molecule2d(
        tri_dict,
        color_bonds_by_atom=True,
        show_all_carbons=False,
        show_title=True,
    )

    spec = json.loads(fig.to_json())
    ax0 = spec["axes"][0]

    # Wedge emits 1 filled FillBetween triangle honoring zorder (no overlay Polygon patch)
    assert not any("Polygon" in p for p in ax0["patches"])
    wedge_fills = [s["FillBetween"] for s in ax0["series"] if "FillBetween" in s]
    assert len(wedge_fills) == 1

    # Single (1) + Double (2) + Triple (3) + Aromatic (2) + Dash (6) = 14 Line series
    lines0 = [s["Line"] for s in ax0["series"] if "Line" in s]
    assert len(lines0) == 14
    dashed0 = [ln for ln in lines0 if ln["linestyle"] == "Dashed"]
    assert len(dashed0) == 1

    # Interior degree-4 carbon is implicit; heteroatoms + title are annotated
    ann_texts0 = [a["text"] for a in ax0["annotations"]]
    assert "C" not in ann_texts0
    assert "OH" in ann_texts0
    assert any(t.startswith("N") for t in ann_texts0)
    assert "S" in ann_texts0
    assert "Cl" in ann_texts0
    assert "P" in ann_texts0
    assert "F" in ann_texts0
    assert "Custom Stereocenter" in ann_texts0

    # Verify CPK color distinction (O red vs N blue)
    o_col = next(a["color"] for a in ax0["annotations"] if a["text"] == "OH")
    n_col = next(a["color"] for a in ax0["annotations"] if a["text"].startswith("N"))
    assert o_col["r"] > o_col["b"]
    assert n_col["b"] > n_col["r"]

    # Empty atoms list is a clean no-op
    fig_empty, ax_empty = plt.subplots()
    ax_empty.molecule2d([], [])
    assert json.loads(fig_empty.to_json())["axes"][0]["series"] == []

    _assert_all_backends(fig, ("Custom Stereocenter", "Cyclopropenone-like"))


# ============================================================================
# 5. Input Validation & Edge Cases
# ============================================================================


def test_phase_mol_input_validation_errors() -> None:
    _fig, ax = plt.subplots()

    # tie_line validation
    with pytest.raises(ValueError):
        ax.tie_line(0.2, 0.8, 0.5)  # missing temperature for scalar endpoints
    with pytest.raises(ValueError):
        ax.tie_line((0.2, 500.0), (0.8, 520.0), 0.5)  # mismatched temperatures
    with pytest.raises(ValueError):
        ax.tie_line((0.5, 500.0), (0.5, 500.0), 0.5)  # coincident endpoints
    with pytest.raises(ValueError):
        ax.tie_line((float("nan"), 500.0), (0.8, 500.0), 0.5)
    with pytest.raises(ValueError):
        ax.tie_line((0.2, 500.0), (0.8, 500.0), (0.5, 550.0))  # mismatched x0 temp
    with pytest.raises(ValueError):
        ax.tie_line((0.2, 0.5, 0.3), (0.2, 0.5, 0.3), (0.2, 0.5, 0.3), ternary=True)
    with pytest.raises(ValueError):
        ax.tie_line((0.0, 0.0, 0.0), (0.2, 0.5, 0.3), (0.1, 0.25, 0.15), ternary=True)

    # molecule2d validation
    with pytest.raises(ValueError):
        ax.molecule2d("not_a_preset")
    with pytest.raises(ValueError):
        ax.molecule2d("benzene", bonds=[(0, 1)])
    with pytest.raises(ValueError):
        ax.molecule2d([("C", math.nan, 0.0)], [])
    with pytest.raises(ValueError):
        ax.molecule2d([("C", 0.0, 0.0)], [(0, 5)])
    with pytest.raises(ValueError):
        ax.molecule2d([("C", 0.0, 0.0), ("O", 1.4, 0.0)], [(0, 1, "quadruple")])
    with pytest.raises(ValueError):
        ax.molecule2d([], [(0, 1)])
    with pytest.raises(ValueError):
        ax.molecule2d("water", box=(0.1, 0.1, 0.5, 0.5), inset=(0.1, 0.1, 0.5, 0.5))
    with pytest.raises(ValueError):
        ax.molecule2d("water", inset=(0.1, 0.1, -0.5, 0.5))
