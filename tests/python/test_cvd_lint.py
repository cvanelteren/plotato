"""Comprehensive tests for Plotato's pure-Rust CVD simulator and publication linter."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import plotato as plt
import pytest
from plotato.codemode import CodeModeServer, plotato_inspect, plotato_schema

# ---------------------------------------------------------------------------
# 1. Physiological CVD simulation & colorimetry
# ---------------------------------------------------------------------------


def test_severity_zero_is_exact_identity():
    colors = ["#000000", "#ffffff", "#dc1e1e", "#1ea028", "#0072b2", "#e69f00"]
    for kind in ("protanopia", "deuteranopia", "tritanopia", "achromatopsia"):
        for c in colors:
            assert plt.simulate_cvd(c, kind=kind, severity=0.0) == c
        assert plt.simulate_cvd((220, 30, 30), kind=kind, severity=0.0) == (220, 30, 30)
        assert plt.simulate_cvd((220, 30, 30, 128), kind=kind, severity=0.0) == (
            220,
            30,
            30,
            128,
        )


def test_neutral_grays_are_invariant_under_all_cvd_modes():
    for kind in ("protanopia", "deuteranopia", "tritanopia", "achromatopsia"):
        for sev in (0.0, 0.5, 1.0):
            for g in (0, 64, 128, 192, 255):
                sr, sg, sb = plt.simulate_cvd((g, g, g), kind=kind, severity=sev)
                assert abs(sr - g) <= 1
                assert abs(sg - g) <= 1
                assert abs(sb - g) <= 1


def test_red_green_collapse_vs_okabe_ito_separation():
    red = "#dc1e1e"
    green = "#1ea028"
    normal_de = plt.perceptual_delta_e(red, green)
    assert normal_de > 60.0

    # Deuteranopia near-total collapse, Protanopia strong collapse
    sim_r_d = plt.simulate_cvd(red, kind="deuteranopia", severity=1.0)
    sim_g_d = plt.simulate_cvd(green, kind="deuteranopia", severity=1.0)
    assert plt.perceptual_delta_e(sim_r_d, sim_g_d) < 10.0

    sim_r_p = plt.simulate_cvd(red, kind="protanopia", severity=1.0)
    sim_g_p = plt.simulate_cvd(green, kind="protanopia", severity=1.0)
    assert plt.perceptual_delta_e(sim_r_p, sim_g_p) < normal_de * 0.4

    bad = plt.check_palette([red, green], severity=1.0, min_delta_e=12.0)
    assert bad["ok"] is False
    assert bad["total_conflicts"] >= 1
    assert len(bad["conflicts"]["deuteranopia"]) == 1

    # Plotato default 6-color Okabe-Ito colorblind cycle passes all 3 dichromacies at ΔE*00=12.0
    cb = plt.check_palette("colorblind", severity=1.0, min_delta_e=12.0)
    assert cb["ok"] is True
    assert cb["total_conflicts"] == 0

    # Full 7-color Okabe-Ito core passes at ΔE*00=11.0
    okabe_ito = [
        "#0072b2",
        "#e69f00",
        "#009e73",
        "#cc79a7",
        "#56b4e9",
        "#d55e00",
        "#f0e442",
    ]
    oi = plt.check_palette(okabe_ito, severity=1.0, min_delta_e=11.0)
    assert oi["ok"] is True
    assert oi["total_conflicts"] == 0


def test_wcag_contrast_bounds_and_symmetry():
    assert pytest.approx(plt.wcag_contrast("#000000", "#ffffff"), rel=1e-9) == 21.0
    assert (
        pytest.approx(plt.wcag_contrast((0, 0, 0), (255, 255, 255)), rel=1e-9) == 21.0
    )
    assert (
        pytest.approx(plt.wcag_contrast((0.0, 0.0, 0.0), (1.0, 1.0, 1.0)), rel=1e-9)
        == 21.0
    )
    assert pytest.approx(plt.wcag_contrast("#336699", "#336699"), rel=1e-9) == 1.0
    assert pytest.approx(
        plt.wcag_contrast("#2b5b84", "#f8f9fa"), rel=1e-12
    ) == plt.wcag_contrast("#f8f9fa", "#2b5b84")


def test_simulate_cvd_on_numpy_arrays_and_tuples():
    # uint8 RGBA array preserves alpha verbatim
    img = np.zeros((4, 5, 4), dtype=np.uint8)
    img[:, :, 0] = 220
    img[:, :, 1] = 30
    img[:, :, 2] = 30
    img[:, :, 3] = 173
    img[0, 0, 3] = 0
    sim = plt.simulate_cvd(img, kind="deuteranopia", severity=1.0)
    assert sim.shape == img.shape
    assert sim.dtype == np.uint8
    assert np.all(sim[:, :, 3] == img[:, :, 3])
    assert tuple(sim[1, 1, :3]) == plt.simulate_cvd((220, 30, 30), kind="deuteranopia")
    # Fully transparent pixel untouched
    assert tuple(sim[0, 0]) == (220, 30, 30, 0)

    # uint8 RGB array
    rgb_img = np.full((3, 3, 3), [220, 30, 30], dtype=np.uint8)
    sim_rgb = plt.simulate_cvd(rgb_img, kind="protanopia", severity=0.7)
    assert sim_rgb.shape == (3, 3, 3)
    assert sim_rgb.dtype == np.uint8
    assert tuple(sim_rgb[0, 0]) == plt.simulate_cvd(
        (220, 30, 30), kind="protanopia", severity=0.7
    )

    # Float tuple preserves alpha
    ft = plt.simulate_cvd((0.8, 0.2, 0.2, 0.5), kind="tritanopia", severity=0.6)
    assert len(ft) == 4
    assert ft[3] == pytest.approx(0.5)

    # Hex with alpha preserves alpha
    hx = plt.simulate_cvd("#dc1e1e80", kind="protanopia", severity=1.0)
    assert hx.startswith("#") and hx.endswith("80") and len(hx) == 9


# ---------------------------------------------------------------------------
# 2. Publication Linter (`Figure.check(...)`) covering all 10 lint rules
# ---------------------------------------------------------------------------


def test_clean_okabe_ito_nature_figure_passes_cleanly():
    fig, ax = plt.subplots(journal="nature", columns=1)
    ax.plot([0, 1, 2, 3], [0.2, 1.1, 0.9, 1.8], label="Control")
    ax.plot([0, 1, 2, 3], [0.4, 0.8, 1.5, 1.2], label="Treatment")
    ax.format(xlabel="Time ($t$)", ylabel="Signal ($y$)", title="Response")
    ax.legend(loc="upper left")

    report = fig.check(journal="nature", cvd=True)
    assert isinstance(report, plt.CheckReport)
    assert report.ok is True
    assert report.error_count == 0
    assert report.warning_count == 0
    assert report.score == 100
    assert report.journal == "nature"
    assert "PASS" in str(report)
    assert "PASS" in report._repr_html_()
    as_dict = report.to_dict()
    assert as_dict["ok"] is True
    assert json.loads(report.to_json())["score"] == 100
    assert report["score"] == 100
    assert "findings" in report


def test_lint_rule_cvd_palette_conflict_and_redundant_linestyle():
    fig, ax = plt.subplots()
    ax.plot([0, 1, 2], [0, 1, 2], color="#dc1e1e", label="Red")
    ax.plot([0, 1, 2], [0.5, 1.5, 2.5], color="#1ea028", label="Green")
    ax.format(xlabel="X", ylabel="Y")
    ax.legend()

    report = fig.check()
    codes = {f.code for f in report.findings}
    assert "cvd_palette_conflict" in codes
    assert len(report.warnings) >= 1

    # Distinct linestyles differentiate redundantly -> clears CVD palette warning
    fig2, ax2 = plt.subplots()
    ax2.plot([0, 1, 2], [0, 1, 2], color="#dc1e1e", linestyle="-", label="Red")
    ax2.plot([0, 1, 2], [0.5, 1.5, 2.5], color="#1ea028", linestyle="--", label="Green")
    ax2.format(xlabel="X", ylabel="Y")
    ax2.legend()
    report2 = fig2.check()
    assert "cvd_palette_conflict" not in {f.code for f in report2.findings}


def test_lint_rule_cvd_colormap_risk():
    fig, ax = plt.subplots()
    z = np.arange(16, dtype=float).reshape(4, 4)
    m = ax.heatmap(z, cmap="jet")
    ax.colorbar(m, label="Value")
    ax.format(xlabel="Col", ylabel="Row")

    report = fig.check()
    codes = {f.code for f in report.findings}
    assert "cvd_colormap_risk" in codes

    # Perceptually uniform Viridis clears colormap risk
    fig2, ax2 = plt.subplots()
    m2 = ax2.heatmap(z, cmap="Viridis")
    ax2.colorbar(m2, label="Value")
    ax2.format(xlabel="Col", ylabel="Row")
    assert "cvd_colormap_risk" not in {f.code for f in fig2.check().findings}


def test_lint_rule_low_text_contrast_and_font_too_small():
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1])
    ax.format(
        xlabel="X",
        ylabel="Y",
        title="Pale Title",
        titlecolor="#e6e6e6",
        titlesize=3.0,
    )
    ax.text(0.5, 0.5, "Tiny Ghost", color="#efefef", fontsize=3.0)

    report = fig.check()
    codes = {f.code for f in report.findings}
    assert "low_text_contrast" in codes
    assert "font_too_small" in codes
    assert report.ok is False
    assert len(report.errors) >= 1


def test_lint_rule_journal_width_mismatch():
    fig, ax = plt.subplots(figsize=(12.0, 4.0))
    ax.plot([0, 1], [0, 1])
    ax.format(xlabel="X", ylabel="Y")

    report = fig.check(journal="nature")
    codes = {f.code for f in report.findings}
    assert "journal_width_mismatch" in codes


def test_lint_rule_missing_axis_labels_and_unlabeled_legend():
    fig, ax = plt.subplots()
    ax.plot([0, 1, 2], [0, 1, 2], label="Model A")
    ax.plot([0, 1, 2], [2, 1, 0], label="Model B")

    report = fig.check()
    codes = {f.code for f in report.findings}
    assert "missing_axis_labels" in codes
    assert "legend_duplicate_or_unlabeled" in codes


def test_lint_rule_tick_label_overlap():
    fig, ax = plt.subplots(figsize=(2.2, 2.0))
    xs = list(range(12))
    ax.plot(xs, xs)
    ax.format(
        xlabel="X",
        ylabel="Y",
        xticks=xs,
        xticklabels=[f"Category_{i:02d}_Long" for i in xs],
    )

    report = fig.check()
    codes = {f.code for f in report.findings}
    assert "tick_label_overlap" in codes


def test_lint_rule_canvas_clipping_and_panel_overlap():
    # Very long suptitle on tiny canvas triggers canvas_clipping
    fig, ax = plt.subplots(figsize=(1.8, 1.8))
    ax.plot([0, 1], [0, 1])
    fig.suptitle(
        "An Extraordinarily Long Figure Suptitle That Escapes Narrow Canvas Bounds Easily"
    )
    report = fig.check()
    assert "canvas_clipping" in {f.code for f in report.findings}

    # Two subplots assigned to the same grid cell overlap -> panel_overlap
    fig2, axs = plt.subplots(1, 2, figsize=(4.0, 2.5))
    axs[0].plot([0, 1], [0, 1])
    axs[1].plot([0, 1], [1, 0])
    spec = json.loads(fig2.to_json())
    spec["axes"][1]["cell"] = {"row": 0, "col": 0, "rowspan": 1, "colspan": 1}
    fig_overlap = plt.Figure.from_json(json.dumps(spec))
    report2 = fig_overlap.check()
    assert "panel_overlap" in {f.code for f in report2.findings}
    assert report2.ok is False


# ---------------------------------------------------------------------------
# 3. Figure CVD rendering & 2x2 preview plate
# ---------------------------------------------------------------------------


def test_figure_simulate_cvd_and_preview_plate(tmp_path: Path):
    fig, ax = plt.subplots(figsize=(4.0, 3.0))
    ax.plot([0, 1, 2], [0, 1, 2], color="#dc1e1e", label="Red")
    ax.plot([0, 1, 2], [2, 1, 0], color="#1ea028", label="Green")
    ax.format(xlabel="X", ylabel="Y", title="Red vs Green")
    ax.legend()

    out_file = tmp_path / "sim_deutan.png"
    png_bytes = fig.simulate_cvd("deuteranopia", severity=1.0, dpi=96, save=out_file)
    assert png_bytes[:8] == b"\x89PNG\r\n\x1a\n"
    assert len(png_bytes) > 300
    assert out_file.is_file()
    assert out_file.read_bytes() == png_bytes

    # Top-level simulate_cvd also accepts Figure directly
    png_top = plt.simulate_cvd(fig, kind="protanopia", severity=0.9, dpi=96)
    assert png_top[:8] == b"\x89PNG\r\n\x1a\n"
    assert png_top != png_bytes

    # 2x2 comparison preview plate
    preview = fig.cvd_preview(severity=1.0, dpi=80)
    assert isinstance(preview, plt.Figure)
    assert len(preview.axes) == 4
    preview_svg = preview.to_svg()
    assert "Normal Vision" in preview_svg
    assert "Protanopia" in preview_svg
    assert "Deuteranopia" in preview_svg
    assert "Tritanopia" in preview_svg
    preview_png = preview.to_png(dpi=80, backend="cpu")
    assert preview_png[:8] == b"\x89PNG\r\n\x1a\n"


# ---------------------------------------------------------------------------
# 4. Code Mode & MCP integration (`plotato_inspect(..., cvd=True, journal=...)`)
# ---------------------------------------------------------------------------


def test_codemode_inspect_with_cvd_and_journal_and_schema():
    fig, ax = plt.subplots(figsize=(10.0, 4.0))
    ax.plot([0, 1, 2], [0, 1, 2], color="#dc1e1e", label="Red")
    ax.plot([0, 1, 2], [2, 1, 0], color="#1ea028", label="Green")
    ax.format(xlabel="X", ylabel="Y")
    ax.legend()

    insp = plotato_inspect(fig, cvd=True, journal="nature")
    assert "check" in insp
    codes = {f["code"] for f in insp["check"]["findings"]}
    assert "cvd_palette_conflict" in codes
    assert "journal_width_mismatch" in codes
    assert "Publication check:" in insp["summary"]

    # Stateful CodeModeServer MCP tool call with cached figure_id
    server = CodeModeServer()
    exec_res = server.call_tool(
        "plotato_exec",
        {
            "spec": json.loads(fig.to_json()),
            "output_format": "svg",
            "return_base64": False,
        },
    )
    fig_id = exec_res["figure_id"]
    mcp_insp = server.call_tool(
        "plotato_inspect",
        {"figure_id": fig_id, "cvd": True, "journal": "nature"},
    )
    assert mcp_insp["figure_id"] == fig_id
    assert "check" in mcp_insp
    assert "cvd_palette_conflict" in {f["code"] for f in mcp_insp["check"]["findings"]}

    # Schema discovery includes accessibility topic and new symbols
    schema_res = plotato_schema(topic="accessibility")
    syms = {entry["symbol"] for entry in schema_res["symbols"]}
    assert {
        "Figure.check",
        "Figure.simulate_cvd",
        "Figure.cvd_preview",
        "plt.simulate_cvd",
        "plt.wcag_contrast",
        "plt.check_palette",
    }.issubset(syms)


# ---------------------------------------------------------------------------
# 5. Edge cases & strict error handling
# ---------------------------------------------------------------------------


def test_error_handling_and_empty_figure():
    fig, _ = plt.subplots()
    # Empty figure checks cleanly without crashing
    empty_report = fig.check()
    assert empty_report.ok is True
    assert empty_report.error_count == 0

    # Invalid CVD type
    with pytest.raises(ValueError):
        plt.simulate_cvd("#ff0000", kind="not_a_cvd")
    with pytest.raises(ValueError):
        fig.simulate_cvd("not_a_cvd")

    # Out-of-range / non-finite severity
    for bad_sev in (-0.1, 1.1, float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError):
            plt.simulate_cvd("#ff0000", severity=bad_sev)
        with pytest.raises(ValueError):
            fig.simulate_cvd("deuteranopia", severity=bad_sev)
        with pytest.raises(ValueError):
            fig.cvd_preview(severity=bad_sev)
        with pytest.raises(ValueError):
            fig.check(cvd_severity=bad_sev)

    # Invalid DPI
    for bad_dpi in (0.0, -10.0, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            fig.simulate_cvd("deuteranopia", dpi=bad_dpi)
        with pytest.raises(ValueError):
            fig.cvd_preview(dpi=bad_dpi)

    # Invalid journal
    with pytest.raises(ValueError):
        fig.check(journal="nonexistent_journal")

    # Invalid colors
    with pytest.raises(ValueError):
        plt.simulate_cvd("not_a_valid_color_xyz")
    with pytest.raises(ValueError):
        plt.wcag_contrast("not_a_color", "#ffffff")
    with pytest.raises(ValueError):
        plt.simulate_cvd((300, 0, 0))
    with pytest.raises(ValueError):
        plt.simulate_cvd((0.5, 1.5, 0.0))


# ---------------------------------------------------------------------------
# 6. QA Regression Suite (Machado 0.1 tables, WCAG alpha, non-destructive
#    snapshots, annotated heatmaps, nested axes, rotated y-ticks, MCP null)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "cvd,reference",
    [("protan", (180, 86, 0)), ("deutan", (195, 118, 0)), ("tritan", (255, 0, 19))],
)
def test_machado_2009_50_percent_exact_samples(
    cvd: str, reference: tuple[int, int, int]
):
    assert plt.simulate_cvd((255, 0, 0), cvd, 0.5) == reference


@pytest.mark.parametrize("alpha", [0, 128])
@pytest.mark.parametrize("as_hex", [True, False])
def test_wcag_contrast_alpha_compositing_and_validation(alpha: int, as_hex: bool):
    fg = f"#000000{alpha:02x}" if as_hex else (0, 0, 0, alpha)
    expected = plt.wcag_contrast((255 - alpha,) * 3, "white")
    assert plt.wcag_contrast(fg, "white") == pytest.approx(expected)

    for bad_alpha in (999, -1, float("nan"), float("inf")):
        with pytest.raises((ValueError, TypeError)):
            plt.wcag_contrast((0, 0, 0, bad_alpha), "white")


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("sev", [0.0, 1.0])
def test_float_tuple_and_array_identity_and_alpha_preservation(dtype, sev: float):
    tup = (0.123, 0.456, 0.789, 0.333)
    assert plt.simulate_cvd(tup, severity=0.0) == tup
    sim_tup = plt.simulate_cvd(tup, severity=1.0)
    assert sim_tup[3] == 0.333

    arr = np.array([[[0.123, 0.456, 0.789, 0.333]]], dtype=dtype)
    out = plt.simulate_cvd(arr, severity=sev)
    assert out.dtype == dtype
    if sev == 0.0:
        np.testing.assert_array_equal(out, arr)
    else:
        np.testing.assert_array_equal(out[..., 3], arr[..., 3])


@pytest.mark.parametrize("guide", ["legend", "colorbar"])
@pytest.mark.parametrize(
    "op", ["check", "invalid_check", "preview", "render", "inspect"]
)
def test_non_destructive_pending_guide_queue(guide: str, op: str):
    fig, ax = plt.subplots(figsize=(3.0, 2.0))
    if guide == "legend":
        ax.plot([0, 1], [0, 1], label="A")
        ax.plot([0, 1], [1, 0], label="B")
        ax.legend(queue=True)
    else:
        m = ax.heatmap(np.arange(16).reshape(4, 4), annot=False)
        ax.colorbar(m, label="Demo", queue=True, loc="r")
    original = fig._handle.to_json()
    pending = list(fig._guide_queue)
    assert pending

    if op == "check":
        r = fig.check()
        assert "legend_duplicate_or_unlabeled" not in {f.code for f in r.findings}
    elif op == "invalid_check":
        with pytest.raises(ValueError):
            fig.check(journal="bogus")
    elif op == "preview":
        fig.cvd_preview(dpi=72)
    elif op == "render":
        fig.simulate_cvd(dpi=72)
    else:
        plotato_inspect(fig, cvd=True)

    assert pending == list(fig._guide_queue)
    assert fig._handle.to_json() == original


def test_annotated_heatmaps_pie_rotated_y_marker_and_nested_children():
    # 1. Annotated black/white & Viridis heatmaps have zero false contrast errors
    for cmap, arr in (
        ("gray", np.array([[0.0, 1.0], [1.0, 0.0]])),
        ("Viridis", np.arange(16, dtype=float).reshape(4, 4)),
        ("Viridis_r", np.arange(16, dtype=float).reshape(4, 4)),
    ):
        fig, ax = plt.subplots(figsize=(4.0, 3.0))
        m = ax.heatmap(arr, cmap=cmap, annot=True)
        ax.format(xlabel="Column", ylabel="Row")
        ax.colorbar(m, label="Value")
        assert "low_text_contrast" not in {f.code for f in fig.check().findings}

    # 2. Directly labeled pie does not require a legend
    fig_pie, ax_pie = plt.subplots()
    ax_pie.pie([1, 2, 3], labels=["Apple", "Berry", "Cherry"])
    assert "legend_duplicate_or_unlabeled" not in {
        f.code for f in fig_pie.check().findings
    }

    # 3. 90-degree rotated y-tick labels trigger tick_label_overlap
    fig_y, ax_y = plt.subplots(figsize=(4.0, 3.0))
    xs = list(range(10))
    ax_y.plot(xs, xs)
    ax_y.format(
        xlabel="Time",
        ylabel="Count",
        yticks=xs,
        yticklabels=[f"Long label {i}" for i in xs],
        yrotation=90,
    )
    assert "tick_label_overlap" in {f.code for f in fig_y.check().findings}

    # 4. Marked line vs unmarked line avoids cvd_palette_conflict
    fig_mk, ax_mk = plt.subplots()
    ax_mk.plot([0, 1, 2], [1, 2, 1], color="#dc1e1e", marker="o", label="A")
    ax_mk.plot([0, 1, 2], [2, 1, 2], color="#1ea028", label="B")
    ax_mk.legend()
    assert "cvd_palette_conflict" not in {f.code for f in fig_mk.check().findings}

    # 5. Nested twin, panel, and inset axes are linted recursively
    for kind in ("twin", "panel", "inset"):
        fig_c, ax_c = plt.subplots(figsize=(4.0, 3.0))
        ax_c.plot([0, 1], [1, 0])
        ax_c.format(xlabel="X", ylabel="Y")
        if kind == "twin":
            child = ax_c.twinx()
        elif kind == "panel":
            child = ax_c.panel("r")
        else:
            child = ax_c.inset_axes([0.1, 0.1, 0.3, 0.3])
        child.plot([0, 1], [0, 1], color="#dc1e1e")
        child.plot([0, 1], [1, 0], color="#1ea028")
        child.text(0.5, 0.4, "Ghost", color="white", fontsize=2.0)
        codes = {f.code for f in fig_c.check().findings}
        assert {"cvd_palette_conflict", "font_too_small", "low_text_contrast"} <= codes

    # 6. Duplicate kinds in check_palette are deduplicated cleanly
    rep = plt.check_palette(
        ["#dc1e1e", "#1ea028"], kinds=["deutan", "deuteranopia", "deutan"]
    )
    assert rep["total_conflicts"] == sum(len(v) for v in rep["conflicts"].values())
    assert list(rep["conflicts"].keys()) == ["deuteranopia"]

    # 7. MCP rejects explicit JSON null for boolean cvd
    fig_m, _ = plt.subplots()
    with pytest.raises((ValueError, TypeError)):
        CodeModeServer().call_tool(
            "plotato_inspect",
            {"spec": json.loads(fig_m.to_json()), "cvd": None},
        )


@pytest.mark.parametrize("action", ["check", "simulate_cvd", "cvd_preview", "inspect"])
@pytest.mark.parametrize("queue", [True, False])
def test_snapshot_preserves_facet_queued_legend_on_flush(action: str, queue: bool):
    from plotato.codemode import plotato_inspect

    # Ownership of queued FacetGrid legend slot must survive snapshot operations
    g = plt.facet(
        {"x": [1, 2, 3], "y": [5, 6, 9], "p": ["A", "A", "B"]},
        x="x",
        y="y",
        hue="p",
    )
    g.add_legend(title="First", queue=True)
    slot = g._queued_facet_slot
    if action == "inspect":
        plotato_inspect(g.fig, cvd=True)
    elif action == "simulate_cvd":
        g.fig.simulate_cvd("protanopia", dpi=60)
    elif action == "cvd_preview":
        g.fig.cvd_preview(dpi=60)
    else:
        g.fig.check()
    assert g._queued_facet_slot is slot
    g.add_legend(title="Final", queue=queue)
    titles = [
        v["Legend"]["title"] for v in json.loads(g.to_json())["guides"] if "Legend" in v
    ]
    assert titles == ["Final"]

    # User-added figure legend must coexist cleanly with FacetGrid legend replacement
    g2 = plt.facet(
        {"x": [1, 2, 3], "y": [5, 6, 9], "p": ["A", "A", "B"]},
        x="x",
        y="y",
        hue="p",
    )
    g2.add_legend(title="First", queue=True)
    if action == "inspect":
        plotato_inspect(g2.fig, cvd=True)
    elif action == "simulate_cvd":
        g2.fig.simulate_cvd("protanopia", dpi=60)
    elif action == "cvd_preview":
        g2.fig.cvd_preview(dpi=60)
    else:
        g2.fig.check()
    g2.fig.legend(title="User", loc="b")
    g2.add_legend(title="Final", queue=queue)
    titles2 = [
        v["Legend"]["title"]
        for v in json.loads(g2.to_json())["guides"]
        if "Legend" in v
    ]
    assert sorted(titles2) == ["Final", "User"]
