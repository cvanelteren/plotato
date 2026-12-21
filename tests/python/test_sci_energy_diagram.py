"""Tests for Plotato reaction coordinate and potential energy surface diagrams."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import plotato as plt
import pytest
from plotato.chem import EnergyBracket, EnergyPathway, EnergyState, energy_diagram

_FORBIDDEN_DOTS = ("\u00b7", "\u2022", "\u25cf")


def _assert_all_backends(
    fig: plt.Figure,
    *,
    expected_svg_substrings: tuple[str, ...] = (),
    check_wgpu_png: bool = False,
) -> tuple[str, bytes, bytes]:
    """Render ``fig`` across SVG, PDF, and PNG and assert valid output."""
    svg = fig.to_svg()
    assert isinstance(svg, str)
    assert "<svg" in svg
    assert "</svg>" in svg
    for needle in expected_svg_substrings:
        assert needle in svg, f"Expected {needle!r} in SVG output"
    for dot in _FORBIDDEN_DOTS:
        assert dot not in svg, f"Forbidden dot {dot!r} found in SVG output"

    pdf = fig.to_pdf()
    assert isinstance(pdf, (bytes, bytearray))
    assert pdf.startswith(b"%PDF-")
    assert len(pdf) > 500

    png_cpu = fig.to_png(dpi=96.0, backend="cpu")
    assert isinstance(png_cpu, (bytes, bytearray))
    assert png_cpu.startswith(b"\x89PNG\r\n\x1a\n")
    assert len(png_cpu) > 500

    if check_wgpu_png:
        png_default = fig.to_png(dpi=96.0)
        assert png_default.startswith(b"\x89PNG\r\n\x1a\n")
        assert len(png_default) > 500

    return svg, pdf, png_cpu


def _line_series(ax_spec: dict[str, Any]) -> list[dict[str, Any]]:
    return [s["Line"] for s in ax_spec["series"] if "Line" in s]


def _arrow_patches(ax_spec: dict[str, Any]) -> list[dict[str, Any]]:
    return [p["Arrow"] for p in ax_spec["patches"] if "Arrow" in p]


def test_single_pathway_levels_labels_clean_axes_and_backends() -> None:
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    states = [
        EnergyState("R", 0.0, sublabel="Reactant"),
        EnergyState("TS1", 18.4, is_transition_state=True),
        EnergyState("P", -12.6, sublabel="Product"),
    ]
    ret = ax.energy_diagram(states, title="Single-Step Reaction Profile")
    assert ret is ax

    spec = json.loads(fig.to_json())
    ax_spec = spec["axes"][0]
    lines = _line_series(ax_spec)

    # 2 dashed connectors + 3 thick solid horizontal level bars = 5 Line series
    assert len(lines) == 5
    level_bars = [
        ln
        for ln in lines
        if ln["linestyle"] == "Solid" and ln["linewidth"] == pytest.approx(3.2)
    ]
    connectors = [ln for ln in lines if ln["linestyle"] == "Dashed"]
    assert len(level_bars) == 3
    assert len(connectors) == 2

    # Level bar geometry and z-ordering (bars above connectors)
    expected_energies = [0.0, 18.4, -12.6]
    for idx, (bar, expected_e) in enumerate(zip(level_bars, expected_energies)):
        assert len(bar["x"]) == 2
        assert len(bar["y"]) == 2
        assert bar["y"] == [pytest.approx(expected_e), pytest.approx(expected_e)]
        assert bar["x"][1] - bar["x"][0] == pytest.approx(0.42)
        assert 0.5 * (bar["x"][0] + bar["x"][1]) == pytest.approx(float(idx))
        assert bar["zorder"] > connectors[0]["zorder"]

    # Annotations: numeric energies, transition-state dagger, and sublabels
    ann_texts = [a["text"] for a in ax_spec["annotations"]]
    for expected_txt in (
        "0.0",
        "18.4",
        "-12.6",
        r"TS1$^\ddagger$",
        "R\nReactant",
        "P\nProduct",
    ):
        assert expected_txt in ann_texts
    for txt in ann_texts:
        for dot in _FORBIDDEN_DOTS:
            assert dot not in txt

    # Clean axes: left/bottom spines only, hidden reaction-coordinate x-ticks
    cfg = ax_spec["config"]
    assert cfg["spines"] == {
        "left": True,
        "right": False,
        "top": False,
        "bottom": True,
    }
    assert cfg["xticks"] == []
    assert cfg["xticklabels"] == []
    assert cfg["minor_ticks_x"] is False
    assert cfg["grid_x"] is False
    assert cfg["xlabel"] == "Reaction coordinate"
    assert cfg["ylabel"] == r"Free energy ($\Delta G$, kcal/mol)"

    _assert_all_backends(
        fig,
        expected_svg_substrings=(
            "Single-Step Reaction Profile",
            "Reaction coordinate",
            "Free energy",
            "kcal/mol",
            "Reactant",
            "TS1",
            "Product",
            "18.4",
            "-12.6",
        ),
        check_wgpu_png=True,
    )


def test_single_pathway_input_variants_and_custom_labels() -> None:
    # 1. Functional entry point with {state_label: energy} dict and custom units/symbol
    fig1, ax1 = plt.subplots(figsize=(5.5, 3.8))
    ret = energy_diagram(
        ax1,
        {"SM": 0.0, "TS": 21.35, "Prod": -5.42},
        energy_label="Enthalpy",
        energy_symbol=r"\Delta H",
        units="kJ/mol",
        value_decimals=2,
        show_sign=True,
        show_zero_line=True,
    )
    assert ret is ax1

    spec1 = json.loads(fig1.to_json())
    ax1_spec = spec1["axes"][0]
    assert ax1_spec["config"]["ylabel"] == r"Enthalpy ($\Delta H$, kJ/mol)"
    ann1 = [a["text"] for a in ax1_spec["annotations"]]
    assert "0.00" in ann1
    assert "+21.35" in ann1
    assert "-5.42" in ann1
    hlines = [p["HLine"] for p in ax1_spec["patches"] if "HLine" in p]
    assert len(hlines) == 1
    assert hlines[0]["y"] == pytest.approx(0.0)
    _assert_all_backends(fig1, expected_svg_substrings=("Enthalpy", "kJ/mol", "+21.35"))

    # 2. Tuple forms (label, energy), (label, energy, is_ts), (label, energy, is_ts, pos)
    #    and NumPy 1D array input
    fig2, axs2 = plt.subplots(1, 2, figsize=(8.8, 3.6))
    axs2[0].energy_diagram(
        [
            ("A", 0.0),
            ("TS", 14.0, True, 0.8),
            ("B", -4.0, False, 2.2),
        ],
        show_transition_state_dagger=False,
    )
    axs2[1].energy_diagram(np.array([0.0, 12.0, -3.0]), clean_axes=False)

    spec2 = json.loads(fig2.to_json())
    bars0 = [
        ln
        for ln in _line_series(spec2["axes"][0])
        if ln["linestyle"] == "Solid" and ln["linewidth"] == pytest.approx(3.2)
    ]
    centers0 = [0.5 * (b["x"][0] + b["x"][1]) for b in bars0]
    assert centers0 == pytest.approx([0.0, 0.8, 2.2])
    ann0 = [a["text"] for a in spec2["axes"][0]["annotations"]]
    assert "TS" in ann0
    assert r"TS$^\ddagger$" not in ann0
    assert spec2["axes"][1]["config"]["spines"] is None
    _assert_all_backends(fig2)


def test_multi_pathway_overlay_legend_dedup_and_collision_avoidance() -> None:
    fig, axs = plt.subplots(1, 2, figsize=(10.5, 4.2))

    # Panel 0: Catalyzed vs Uncatalyzed pathways sharing R and P endpoints
    uncatalyzed = EnergyPathway(
        states=[
            EnergyState("R", 0.0, position=0.0),
            EnergyState("TS (uncat.)", 24.5, position=1.5, is_transition_state=True),
            EnergyState("P", -10.0, position=3.0),
        ],
        name="Uncatalyzed",
        linestyle="--",
    )
    catalyzed = EnergyPathway(
        states=[
            EnergyState("R", 0.0, position=0.0),
            EnergyState("TS1", 11.2, position=1.0, is_transition_state=True),
            EnergyState("Int", -2.4, position=1.5),
            EnergyState("TS2", 9.8, position=2.0, is_transition_state=True),
            EnergyState("P", -10.0, position=3.0),
        ],
        name="Catalyzed",
        linestyle="-",
    )
    axs[0].energy_diagram(
        [uncatalyzed, catalyzed],
        connectors="smooth",
        color=["#64748b", "#0f766e"],
        legend="ur",
        title="Catalytic vs. Uncatalyzed",
    )

    # Panel 1: Tightly overlapping pathways via dict input at identical x and close energy
    axs[1].energy_diagram(
        {
            "Path A": [("R", 0.0, 0.0), ("TS-A", 15.2, True, 1.0), ("P", -4.0, 2.0)],
            "Path B": [("R", 0.0, 0.0), ("TS-B", 14.9, True, 1.0), ("P", -4.0, 2.0)],
        },
        connectors="dashed",
        legend="ur",
        title="Collision Avoidance",
    )

    spec = json.loads(fig.to_json())

    # Panel 0: legend label appears exactly once per pathway with distinct colors
    ax0_lines = _line_series(spec["axes"][0])
    labeled = [
        (ln["label"], ln["color"]) for ln in ax0_lines if ln["label"] is not None
    ]
    assert [lbl for lbl, _ in labeled] == ["Uncatalyzed", "Catalyzed"]
    assert labeled[0][1] != labeled[1][1]

    # Shared R (0.0) and P (-10.0) labels/values are deduplicated
    ax0_anns = [a["text"] for a in spec["axes"][0]["annotations"]]
    assert ax0_anns.count("R") == 1
    assert ax0_anns.count("0.0") == 1
    assert ax0_anns.count("P") == 1
    assert ax0_anns.count("-10.0") == 1

    # Panel 1: collision avoidance separates 15.2 and 14.9 vertically > raw 0.3 diff
    ax1_anns = spec["axes"][1]["annotations"]
    val_a = next(a for a in ax1_anns if a["text"] == "15.2")
    val_b = next(a for a in ax1_anns if a["text"] == "14.9")
    assert abs(val_a["y"] - val_b["y"]) > 0.8

    _assert_all_backends(
        fig,
        expected_svg_substrings=(
            "Uncatalyzed",
            "Catalyzed",
            "Path A",
            "Path B",
            "24.5",
            "11.2",
        ),
    )


@pytest.mark.parametrize(
    ("connector_arg", "expected_linestyle", "expected_len"),
    [
        ("dashed", "Dashed", 2),
        ("--", "Dashed", 2),
        ("solid", "Solid", 2),
        ("-", "Solid", 2),
        ("smooth", "Solid", 36),
        ("hermite", "Solid", 36),
        ("pes", "Solid", 36),
    ],
)
def test_connector_styles_and_hermite_properties(
    connector_arg: str,
    expected_linestyle: str,
    expected_len: int,
) -> None:
    fig, ax = plt.subplots(figsize=(5.4, 3.8))
    level_width = 0.40
    ax.energy_diagram(
        [("R", 0.0), ("TS", 22.0, True), ("P", -6.0)],
        connectors=connector_arg,
        level_width=level_width,
        level_linewidth=3.5,
        smooth_samples=36,
    )

    spec = json.loads(fig.to_json())
    lines = _line_series(spec["axes"][0])
    # Level bars have linewidth 3.5; connectors have default connector_linewidth 1.35
    connectors = [ln for ln in lines if ln["linewidth"] == pytest.approx(1.35)]
    assert len(connectors) == 2

    for conn in connectors:
        assert conn["linestyle"] == expected_linestyle
        assert len(conn["x"]) == expected_len
        assert len(conn["y"]) == expected_len

    if expected_len > 2:
        # Check Hermite cubic properties on R -> TS (x: 0.2 -> 0.8, y: 0.0 -> 22.0)
        xs = np.asarray(connectors[0]["x"])
        ys = np.asarray(connectors[0]["y"])
        hw = 0.5 * level_width
        assert xs[0] == pytest.approx(hw)
        assert xs[-1] == pytest.approx(1.0 - hw)
        assert ys[0] == pytest.approx(0.0)
        assert ys[-1] == pytest.approx(22.0)

        # Exact Hermite cubic curve y0 + dy * (3t^2 - 2t^3) and flat endpoint tangency
        t = np.linspace(0.0, 1.0, len(ys))
        expected_ys = ys[0] + (ys[-1] - ys[0]) * (3.0 * t**2 - 2.0 * t**3)
        assert np.allclose(ys, expected_ys, atol=1e-10)

        chord_slope = (ys[-1] - ys[0]) / (xs[-1] - xs[0])
        start_slope = (ys[1] - ys[0]) / (xs[1] - xs[0])
        end_slope = (ys[-1] - ys[-2]) / (xs[-1] - xs[-2])
        assert abs(start_slope) < 0.09 * abs(chord_slope)
        assert abs(end_slope) < 0.09 * abs(chord_slope)

        # Strict monotonicity without overshoot
        assert np.all(np.diff(ys) >= -1e-12)
        assert np.all((ys >= -1e-12) & (ys <= 22.0 + 1e-12))

    _assert_all_backends(fig, expected_svg_substrings=("22.0", "-6.0"))


def test_deltag_and_deltah_brackets_across_backends() -> None:
    fig, axs = plt.subplots(1, 2, figsize=(10.2, 4.2))

    # Panel 0: Single pathway with auto DeltaG‡ (by state label) and shifted custom DeltaH
    axs[0].energy_diagram(
        [("R", 0.0), ("TS1", 18.4, True), ("P", -12.6)],
        connectors="smooth",
        brackets=[
            ("R", "TS1"),
            EnergyBracket(
                "R", "P", label=r"$\Delta H$ = -12.6 kcal/mol", x_offset=0.38
            ),
        ],
        bracket_color="#b91c1c",
        bracket_linewidth=1.2,
        bracket_head_size=6.0,
        title="Activation and Reaction Brackets",
    )

    # Panel 1: Multi-pathway with bracket referencing pathway by name and negative x_offset
    axs[1].energy_diagram(
        {
            "Uncat": [("R", 0.0), ("TS_u", 25.0, True), ("P", -8.0)],
            "Cat": [("R", 0.0), ("TS_c", 11.5, True), ("P", -8.0)],
        },
        connectors="dashed",
        brackets=[
            {"from": "R", "to": "TS_u", "pathway": "Uncat", "x_offset": -0.35},
            {"from_state": 0, "to_state": 1, "pathway": "Cat"},
        ],
        legend="ur",
        title="Pathway-Targeted Brackets",
    )

    spec = json.loads(fig.to_json())

    # Panel 0: 2 brackets -> 4 Arrow patches + dashed witness lines for shifted bracket
    ax0_arrows = _arrow_patches(spec["axes"][0])
    assert len(ax0_arrows) == 4
    # First bracket spans [0.0, 18.4] at x = 1.0 meeting at midpoint 9.2
    assert ax0_arrows[0]["x"] == pytest.approx(1.0)
    assert ax0_arrows[0]["y"] == pytest.approx(18.4)
    assert ax0_arrows[1]["y"] == pytest.approx(0.0)
    assert ax0_arrows[0]["xytext"] == [pytest.approx(1.0), pytest.approx(9.2)]
    assert ax0_arrows[1]["xytext"] == [pytest.approx(1.0), pytest.approx(9.2)]
    assert ax0_arrows[0]["head_length"] == pytest.approx(6.0)
    assert ax0_arrows[0]["linewidth"] == pytest.approx(1.2)
    assert ax0_arrows[0]["color"]["r"] > 0.6

    # Dashed horizontal witness lines:
    # - Bracket 0 (R -> TS1 at x=1.0): 1 witness line from R's right edge (0.21) to 1.0
    # - Bracket 1 (R -> P at x=2.38): 2 witness lines from R (0.21) and P (2.21) to 2.38
    ax0_lines = _line_series(spec["axes"][0])
    witness_lines = [
        ln
        for ln in ax0_lines
        if ln["linestyle"] == "Dashed" and ln["alpha"] == pytest.approx(0.55)
    ]
    assert len(witness_lines) == 3
    assert witness_lines[0]["x"] == [pytest.approx(0.21), pytest.approx(1.0)]
    assert witness_lines[1]["x"] == [pytest.approx(0.21), pytest.approx(2.38)]
    assert witness_lines[2]["x"] == [pytest.approx(2.21), pytest.approx(2.38)]

    ax0_anns = [a["text"] for a in spec["axes"][0]["annotations"]]
    assert r"$\Delta G^\ddagger$ = 18.4 kcal/mol" in ax0_anns
    assert r"$\Delta H$ = -12.6 kcal/mol" in ax0_anns

    # Panel 1: negative x_offset aligns bracket label to the right (left of shaft)
    ax1_anns = spec["axes"][1]["annotations"]
    uncat_br = next(a for a in ax1_anns if "25.0 kcal/mol" in a["text"])
    cat_br = next(a for a in ax1_anns if "11.5 kcal/mol" in a["text"])
    assert uncat_br["align"] == "Right"
    assert cat_br["align"] == "Left"

    _assert_all_backends(
        fig,
        expected_svg_substrings=(
            "18.4 kcal/mol",
            "-12.6 kcal/mol",
            "25.0 kcal/mol",
            "11.5 kcal/mol",
            "Uncat",
            "Cat",
        ),
    )


def test_columnar_input_nonfinite_graceful_handling_and_validation() -> None:
    # Columnar mapping with multi-pathway grouping, non-finite energy/pos, and -0.0 cleanup
    fig, ax = plt.subplots(figsize=(6.0, 4.0))
    ax.energy_diagram(
        {
            "label": ["R", "BadE", "BadPos", "TS", "P"],
            "energy": [-1e-9, float("nan"), 5.0, 14.2, -7.8],
            "position": [0.0, 0.5, float("inf"), 1.0, 2.0],
            "ts": [False, False, False, True, False],
            "pathway": ["Main", "Main", "Main", "Main", "Main"],
        },
        connectors="solid",
        show_values=True,
        show_labels=True,
    )
    spec = json.loads(fig.to_json())
    ax_spec = spec["axes"][0]
    bars = [
        ln
        for ln in _line_series(ax_spec)
        if ln["linestyle"] == "Solid" and ln["linewidth"] == pytest.approx(3.2)
    ]
    # Only the 3 finite states (R, TS, P) emit level bars
    assert len(bars) == 3
    ann_texts = [a["text"] for a in ax_spec["annotations"]]
    assert "0.0" in ann_texts
    assert "-0.0" not in ann_texts
    assert "BadE" not in ann_texts
    assert "BadPos" not in ann_texts
    _assert_all_backends(fig, expected_svg_substrings=("14.2", "-7.8"))

    # Empty pathway inputs succeed cleanly without emitting series
    fig_empty, ax_empty = plt.subplots()
    ax_empty.energy_diagram([])
    ax_empty.energy_diagram({})
    empty_spec = json.loads(fig_empty.to_json())
    assert empty_spec["axes"][0]["series"] == []
    _assert_all_backends(fig_empty)

    # Validation errors on invalid arguments
    _fig_err, ax_err = plt.subplots()
    with pytest.raises(ValueError, match="invalid connector style"):
        ax_err.energy_diagram([("R", 0.0), ("P", -1.0)], connectors="zigzag")  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="out of bounds"):
        ax_err.energy_diagram([("R", 0.0)], brackets=[(0, 5)])

    with pytest.raises(ValueError, match="not found"):
        ax_err.energy_diagram([("R", 0.0), ("P", -2.0)], brackets=[("R", "MISSING")])

    with pytest.raises(ValueError, match="Unknown pathway name"):
        ax_err.energy_diagram(
            {"A": [("R", 0.0), ("P", -2.0)]},
            brackets=[EnergyBracket("R", "P", pathway="NOPE")],
        )

    with pytest.raises(ValueError, match="level_width"):
        ax_err.energy_diagram([("R", 0.0), ("P", -1.0)], level_width=-0.2)

    with pytest.raises(TypeError):
        ax_err.energy_diagram("R->TS->P")
