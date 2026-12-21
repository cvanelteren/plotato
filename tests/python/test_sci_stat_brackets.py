"""Tests for statistical significance brackets (``stat_annotate``) across SVG, PDF, and PNG.

Covers pure-Rust Welch's t-test, Mann-Whitney U test (exact & tie-corrected
asymptotic), star/scientific/combined p-value formatting, multiple-testing
correction, non-overlapping greedy tier stacking, data container resolution,
and rendering across SVG, PDF, and PNG backends.
"""

from __future__ import annotations

import io
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotato as plt
import pytest
from plotato import _plotato as _native
from plotato import bio
from plotato.bio import (
    StatBracketResult,
    adjust_pvalues,
    compute_pvalue,
    format_pvalue,
    mann_whitney_u,
    stat_annotate,
    welch_ttest,
)

try:
    from scipy import stats as scipy_stats
except ImportError:
    scipy_stats = None


def _assert_svg_pdf_png(
    fig: Any,
    *,
    expected_svg_texts: tuple[str, ...] = (),
    tmp_path: Path | None = None,
    stem: str = "stat_brackets",
) -> tuple[str, bytes, bytes]:
    """Assert a Figure renders cleanly to SVG, PDF, and PNG with expected text."""
    svg = fig.to_svg()
    pdf = fig.to_pdf()
    png = fig.to_png(dpi=96.0, backend="cpu")

    assert isinstance(svg, str)
    assert "<svg" in svg and "</svg>" in svg
    for text in expected_svg_texts:
        assert text in svg

    assert isinstance(pdf, bytes)
    assert pdf.startswith(b"%PDF-")
    assert b"%%EOF" in pdf[-64:]
    assert len(pdf) > 500

    assert isinstance(png, bytes)
    assert png[:8] == b"\x89PNG\r\n\x1a\n"
    assert len(png) > 500

    from PIL import Image

    with Image.open(io.BytesIO(png)) as im:
        rgba = np.asarray(im.convert("RGBA"), dtype=np.uint8)
    assert rgba.shape[0] > 50 and rgba.shape[1] > 50
    assert float(np.std(rgba[:, :, :3])) > 5.0

    if tmp_path is not None:
        svg_path = tmp_path / f"{stem}.svg"
        pdf_path = tmp_path / f"{stem}.pdf"
        png_path = tmp_path / f"{stem}.png"
        fig.save(svg_path)
        fig.save(pdf_path)
        fig.save(png_path)
        assert "<svg" in svg_path.read_text(encoding="utf-8")
        assert pdf_path.read_bytes().startswith(b"%PDF-")
        assert png_path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"

    return svg, pdf, png


def _extract_bracket_geometry(
    ax_spec: dict[str, Any], start_series_idx: int = 1
) -> list[tuple[float, float, float, float]]:
    """Return ``(x_lo, x_hi, y_tip, y_bar)`` for emitted 4-point bracket polylines."""
    brackets: list[tuple[float, float, float, float]] = []
    for entry in ax_spec["series"][start_series_idx:]:
        assert "Line" in entry, f"expected Line series for bracket, got {entry!r}"
        line = entry["Line"]
        xs = line["x"]
        ys = line["y"]
        assert len(xs) == 4 and len(ys) == 4
        assert math.isclose(xs[0], xs[1], rel_tol=0.0, abs_tol=1e-9)
        assert math.isclose(xs[2], xs[3], rel_tol=0.0, abs_tol=1e-9)
        assert xs[0] < xs[3]
        assert math.isclose(ys[0], ys[3], rel_tol=0.0, abs_tol=1e-9)
        assert math.isclose(ys[1], ys[2], rel_tol=0.0, abs_tol=1e-9)
        assert ys[1] > ys[0], "bracket horizontal bar must sit above downward tips"
        brackets.append((float(xs[0]), float(xs[3]), float(ys[0]), float(ys[1])))
    return brackets


def _assert_no_same_tier_overlap(
    brackets: list[tuple[float, float, float, float]],
    *,
    y_tol: float = 1e-6,
    x_tol: float = 1e-9,
) -> None:
    """Verify no two brackets sharing the same vertical tier overlap horizontally."""
    for i in range(len(brackets)):
        x1_lo, x1_hi, _, y1 = brackets[i]
        for j in range(i + 1, len(brackets)):
            x2_lo, x2_hi, _, y2 = brackets[j]
            if abs(y1 - y2) <= y_tol:
                assert x1_hi < x2_lo - x_tol or x2_hi < x1_lo - x_tol, (
                    f"brackets {(x1_lo, x1_hi)} and {(x2_lo, x2_hi)} "
                    f"overlap on the same tier y={y1}"
                )


# ---------------------------------------------------------------------------
# 1. Welch's t-test (pure Rust vs SciPy + edge cases)
# ---------------------------------------------------------------------------


def test_welch_ttest_matches_scipy_and_handles_edge_cases() -> None:
    # Balanced unequal-variance, unequal sample sizes, small samples, extreme tail
    cases = [
        (
            [
                27.5,
                21.0,
                19.0,
                23.6,
                17.0,
                17.9,
                16.9,
                20.1,
                21.9,
                22.6,
                23.1,
                19.6,
                19.0,
                21.7,
                21.4,
            ],
            [
                27.1,
                22.0,
                20.8,
                23.4,
                23.4,
                23.5,
                25.8,
                22.0,
                24.8,
                20.2,
                21.9,
                24.2,
                22.9,
                23.7,
                24.2,
            ],
            1e-9,
        ),
        (
            [19.8, 20.4, 19.6, 17.8, 18.5, 18.9, 18.3, 18.9, 19.5, 22.0],
            [
                28.2,
                26.6,
                20.1,
                23.3,
                25.2,
                22.1,
                17.7,
                27.6,
                20.6,
                13.7,
                23.2,
                17.5,
                20.6,
                18.0,
                23.9,
                21.6,
                24.3,
                20.4,
                24.0,
                13.2,
            ],
            1e-9,
        ),
        ([1.0, 2.0, 3.0], [4.0, 5.5, 6.0, 7.5], 1e-9),
        (
            [10.1, 10.2, 9.9, 10.0, 10.3, 9.8, 10.1, 10.0],
            [15.0, 15.2, 14.8, 15.1, 14.9, 15.3, 15.0, 14.9],
            1e-4,
        ),
    ]
    for a, b, rtol in cases:
        p_rust = welch_ttest(a, b)
        p_native = _native.welch_ttest_pvalue(
            np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
        )
        assert p_rust is not None and p_native is not None
        assert p_rust == pytest.approx(p_native, rel=1e-12, abs=0.0)
        if scipy_stats is not None:
            p_scipy = float(scipy_stats.ttest_ind(a, b, equal_var=False).pvalue)
            assert p_rust == pytest.approx(p_scipy, rel=rtol, abs=1e-12)

    # Identical samples -> 1.0
    assert welch_ttest([1.0, 2.0, 3.0, 4.0], [1.0, 2.0, 3.0, 4.0]) == pytest.approx(
        1.0, abs=1e-12
    )

    # Test aliases through compute_pvalue
    a_s = [1.0, 2.0, 3.0, 4.0]
    b_s = [5.0, 6.0, 7.0, 8.0]
    expected = welch_ttest(a_s, b_s)
    for alias in ("welch", "welch_t", "welch-t", "ttest", "t-test", "t_test", "t"):
        assert compute_pvalue(a_s, b_s, test=alias) == pytest.approx(
            expected, abs=1e-12
        )

    # Non-finite / missing values (NaN, Inf, None, pd.NA) are filtered cleanly
    p_dirty = welch_ttest(
        [1.0, None, np.nan, 2.0, np.inf, 3.0],
        pd.Series([4.0, 5.5, pd.NA, -np.inf, 6.0, 7.5]),
    )
    p_clean = welch_ttest([1.0, 2.0, 3.0], [4.0, 5.5, 6.0, 7.5])
    assert p_dirty == pytest.approx(p_clean, abs=1e-12)

    # Degenerate / too-small samples
    assert welch_ttest([], [1.0, 2.0]) is None
    assert welch_ttest([1.0], [1.0, 2.0]) is None
    assert welch_ttest([np.nan, 1.0], [2.0, 3.0]) is None
    assert welch_ttest([5.0, 5.0, 5.0], [5.0, 5.0, 5.0]) == 1.0
    assert welch_ttest([5.0, 5.0, 5.0], [6.0, 6.0, 6.0]) == 0.0

    with pytest.raises(ValueError, match="unknown statistical test"):
        compute_pvalue(a_s, b_s, test="kruskal")


# ---------------------------------------------------------------------------
# 2. Mann-Whitney U test (exact DP + tie-corrected asymptotic)
# ---------------------------------------------------------------------------


def test_mann_whitney_u_matches_scipy_exact_tied_and_asymptotic() -> None:
    # Exact small-sample separated (n1=5, n2=5 -> 2 / C(10,5) = 2/252)
    a_sep = [1.0, 2.0, 3.0, 4.0, 5.0]
    b_sep = [6.0, 7.0, 8.0, 9.0, 10.0]
    p_sep = mann_whitney_u(a_sep, b_sep)
    assert p_sep == pytest.approx(2.0 / 252.0, abs=1e-12)
    if scipy_stats is not None:
        p_sep_scipy = float(
            scipy_stats.mannwhitneyu(
                a_sep, b_sep, alternative="two-sided", method="exact"
            ).pvalue
        )
        assert p_sep == pytest.approx(p_sep_scipy, abs=1e-12)

    # Exact small-sample overlapping (n1=4, n2=5 -> 52/126)
    a_ov = [1.0, 3.0, 5.0, 7.0]
    b_ov = [2.0, 4.0, 6.0, 8.0, 9.0]
    p_ov = mann_whitney_u(a_ov, b_ov)
    assert p_ov == pytest.approx(52.0 / 126.0, abs=1e-12)
    if scipy_stats is not None:
        p_ov_scipy = float(
            scipy_stats.mannwhitneyu(
                a_ov, b_ov, alternative="two-sided", method="exact"
            ).pvalue
        )
        assert p_ov == pytest.approx(p_ov_scipy, abs=1e-12)

    # Tied samples -> tie-corrected, continuity-corrected asymptotic normal
    a_ties = [1.0, 2.0, 2.0, 3.0, 4.0, 4.0, 4.0, 5.0]
    b_ties = [2.0, 3.0, 4.0, 5.0, 5.0, 6.0, 6.0, 7.0]
    p_ties = mann_whitney_u(a_ties, b_ties)
    assert p_ties is not None and 0.0 < p_ties < 1.0
    if scipy_stats is not None:
        p_ties_scipy = float(
            scipy_stats.mannwhitneyu(
                a_ties,
                b_ties,
                alternative="two-sided",
                method="asymptotic",
                use_continuity=True,
            ).pvalue
        )
        assert p_ties == pytest.approx(p_ties_scipy, rel=1e-9, abs=1e-12)

    # Large untied samples (n1=25, n2=25) -> asymptotic normal
    a_lg = [float(2 * i) for i in range(25)]
    b_lg = [float(2 * i) + 10.5 for i in range(25)]
    p_lg = mann_whitney_u(a_lg, b_lg)
    assert p_lg is not None and 0.0 < p_lg < 1.0
    if scipy_stats is not None:
        p_lg_scipy = float(
            scipy_stats.mannwhitneyu(
                a_lg,
                b_lg,
                alternative="two-sided",
                method="asymptotic",
                use_continuity=True,
            ).pvalue
        )
        assert p_lg == pytest.approx(p_lg_scipy, rel=1e-9, abs=1e-12)

    # Direct native function & aliases
    p_native = _native.mann_whitney_u_pvalue(
        np.asarray(a_sep, dtype=np.float64), np.asarray(b_sep, dtype=np.float64)
    )
    assert p_native == pytest.approx(p_sep, abs=1e-12)
    for alias in ("mann_whitney", "mann-whitney", "mwu", "wilcoxon", "rank_sum", "u"):
        assert compute_pvalue(a_sep, b_sep, test=alias) == pytest.approx(
            p_sep, abs=1e-12
        )

    # Degenerate and NaN/Inf filtering
    assert mann_whitney_u([3.0, 3.0, 3.0], [3.0, 3.0, 3.0]) == 1.0
    assert mann_whitney_u([], [1.0, 2.0]) is None
    assert mann_whitney_u([np.nan, np.inf], [1.0]) is None
    assert mann_whitney_u([1.0, np.nan, 2.0, 3.0, 4.0, 5.0], b_sep) == pytest.approx(
        p_sep, abs=1e-12
    )


# ---------------------------------------------------------------------------
# 3. Star, scientific, and combined formatting + multiple-testing correction
# ---------------------------------------------------------------------------


def test_format_pvalue_stars_scientific_both_and_adjust_pvalues() -> None:
    star_cases = [
        (0.25, "ns"),
        (0.05, "ns"),
        (0.049, "*"),
        (0.01, "*"),
        (0.0099, "**"),
        (0.001, "**"),
        (0.0009, "***"),
        (1e-4, "***"),
        (9.9e-5, "****"),
        (0.0, "****"),
        (math.nan, "ns"),
        (-0.01, "ns"),
    ]
    for pval, expected in star_cases:
        assert format_pvalue(pval, format="stars") == expected

    sci_cases = [
        (0.423, "p = 0.42"),
        (0.0456, "p = 0.046"),
        (0.00421, "p = 0.0042"),
        (1.234e-4, "p = 1.23e-4"),
        (9.999e-5, "p = 1.00e-4"),
        (0.0, "p < 1e-300"),
        (math.nan, "p = NaN"),
        (-0.1, "p = NaN"),
    ]
    for pval, expected in sci_cases:
        assert format_pvalue(pval, format="scientific") == expected

    # Aliases & "both" formatting
    assert format_pvalue(0.00421, format="asterisks") == "**"
    assert format_pvalue(0.00421, format="pvalue") == "p = 0.0042"
    assert format_pvalue(0.00421, format="both") == "** (p = 0.0042)"
    assert format_pvalue(2.5e-5, format="full") == "**** (p = 2.50e-5)"

    with pytest.raises(ValueError, match="unknown pvalue format"):
        format_pvalue(0.01, format="percent")

    # Multiple-testing adjustments preserve None/NaN entries without changing m
    raw = [0.001, None, 0.02, 0.04, float("nan"), 0.5]
    bonf = adjust_pvalues(raw, "bonferroni")
    assert bonf[0] == pytest.approx(0.004)
    assert bonf[1] is None
    assert bonf[2] == pytest.approx(0.08)
    assert bonf[3] == pytest.approx(0.16)
    assert math.isnan(bonf[4])  # type: ignore[arg-type]
    assert bonf[5] == pytest.approx(1.0)

    holm = adjust_pvalues([0.001, 0.02, 0.04, 0.5], "holm")
    assert holm == pytest.approx([0.004, 0.06, 0.08, 0.5])

    bh = adjust_pvalues([0.001, 0.02, 0.04, 0.5], "fdr_bh")
    assert bh == pytest.approx([0.004, 0.04, 0.05333333333333334, 0.5])

    assert adjust_pvalues([0.01, 0.2], None) == [0.01, 0.2]
    with pytest.raises(ValueError, match="unknown multiple-testing correction"):
        adjust_pvalues([0.01, 0.02], "tukey")


# ---------------------------------------------------------------------------
# 4. Non-overlapping bracket stacking across SVG, PDF, and PNG
# ---------------------------------------------------------------------------


def test_non_overlapping_bracket_stacking_and_backends(tmp_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.4, 4.4))

    groups = {
        "Ctrl": np.array([4.8, 5.1, 5.3, 4.9, 5.0, 5.2]),
        "Low": np.array([5.4, 5.7, 5.5, 5.8, 5.6, 5.9]),
        "Med": np.array([8.1, 8.5, 8.3, 8.7, 8.4, 8.2]),
        "High": np.array([11.8, 12.2, 12.0, 12.4, 11.9, 12.1]),
    }
    names = list(groups.keys())
    means = [float(np.mean(groups[k])) for k in names]
    ax.bar(np.arange(len(names)), means, width=0.58)
    ax.set_xticks(np.arange(len(names)))
    ax.set_xticklabels(names)
    ax.format(
        title="Dose-Response Group Comparisons",
        xlabel="Treatment ($g$)",
        ylabel="Signal intensity ($I$, a.u.)",
    )

    # Deliberate mix of disjoint short spans, touching spans, and wide spanning pairs.
    pairs = [
        ("Ctrl", "High"),  # span 3 -> highest tier
        ("Ctrl", "Low"),  # span 1 -> tier 0
        ("Med", "High"),  # span 1 -> disjoint from (Ctrl, Low), shares tier 0!
        (
            "Low",
            "Med",
        ),  # span 1 -> touches both tier-0 brackets, must stack above tier 0
        ("Ctrl", "Med"),  # span 2 -> overlaps (Ctrl, Low) and (Low, Med)
    ]
    results = ax.stat_annotate(
        pairs,
        data=groups,
        test="welch",
        format="stars",
    )

    assert len(results) == 5
    assert all(isinstance(r, StatBracketResult) for r in results)
    assert all(r.test == "welch" for r in results)
    assert results[0].x1 == pytest.approx(0.0)
    assert results[0].x2 == pytest.approx(3.0)

    spec = json.loads(fig.to_json())
    ax_spec = spec["axes"][0]
    brackets = _extract_bracket_geometry(ax_spec, start_series_idx=1)
    assert len(brackets) == 5
    assert len(ax_spec["annotations"]) == 5

    # Core stacking invariant: no two brackets on the same tier overlap horizontally.
    _assert_no_same_tier_overlap(brackets)

    # Disjoint brackets (Ctrl, Low) and (Med, High) share tier 0 at the exact same y_bar.
    y_ctrl_low = brackets[1][3]
    y_med_high = brackets[2][3]
    assert y_ctrl_low == pytest.approx(y_med_high, rel=1e-9, abs=1e-9)

    # Touching / overlapping brackets sit strictly higher than tier 0, and (Ctrl, High) is topmost.
    y_low_med = brackets[3][3]
    y_ctrl_med = brackets[4][3]
    y_ctrl_high = brackets[0][3]
    assert y_low_med > y_ctrl_low
    assert y_ctrl_med > y_low_med
    assert y_ctrl_high > y_ctrl_med

    # All bracket tips clear the tallest bar, and auto-expanded ylim clears the top label.
    max_bar = max(means)
    assert all(y_tip > max_bar for _, _, y_tip, _ in brackets)
    ylim = ax_spec["config"]["ylim"]
    assert ylim[0] == pytest.approx(0.0, abs=1e-9)
    max_ann_y = max(float(a["y"]) for a in ax_spec["annotations"])
    assert ylim[1] > max_ann_y

    # Annotations are horizontally centered over their spans.
    for (x_lo, x_hi, _, y_bar), ann in zip(brackets, ax_spec["annotations"]):
        assert ann["x"] == pytest.approx(0.5 * (x_lo + x_hi), abs=1e-9)
        assert ann["y"] > y_bar

    expected_labels = tuple(r.label for r in results if r.label)
    _assert_svg_pdf_png(
        fig,
        expected_svg_texts=(
            "Dose-Response Group Comparisons",
            "Ctrl",
            "High",
            *expected_labels,
        ),
        tmp_path=tmp_path,
        stem="welch_stacked",
    )


def test_mann_whitney_scientific_and_both_formatting_across_backends(
    tmp_path: Path,
) -> None:
    fig, axs = plt.subplots(1, 2, figsize=(9.8, 4.2))

    ctrl = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    mid = np.array([2.0, 4.0, 6.0, 8.0, 9.0])
    hi = np.array([10.0, 11.0, 12.0, 13.0, 14.0])
    samples = [ctrl, mid, hi]

    for ax, fmt, title in (
        (axs[0], "scientific", "Mann-Whitney U (Scientific)"),
        (axs[1], "both", "Mann-Whitney U (Stars + p)"),
    ):
        ax.boxplot(samples, positions=[0.0, 1.0, 2.0])
        ax.set_xticks([0.0, 1.0, 2.0])
        ax.set_xticklabels(["Ctrl", "Mid", "High"])
        ax.format(title=title, xlabel="Cohort ($c$)", ylabel="Score ($s$)")

    res_sci = axs[0].stat_annotate(
        [("Ctrl", "Mid"), ("Ctrl", "High")],
        groups=samples,
        test="mann_whitney",
        format="scientific",
    )
    res_both = bio.stat_annotate(
        axs[1],
        [("Ctrl", "Mid"), ("Ctrl", "High")],
        groups=samples,
        test="mwu",
        format="both",
        correction="holm",
    )

    assert res_sci[0].test == "mann_whitney"
    assert res_sci[0].label == format_pvalue(res_sci[0].pvalue, format="scientific")  # type: ignore[arg-type]
    assert res_sci[1].label == format_pvalue(res_sci[1].pvalue, format="scientific")  # type: ignore[arg-type]

    # Holm-adjusted p-values reflected in "both" labels
    raw_p0 = mann_whitney_u(ctrl, mid)
    raw_p1 = mann_whitney_u(ctrl, hi)
    adj_expected = adjust_pvalues([raw_p0, raw_p1], "holm")
    assert res_both[0].pvalue == pytest.approx(adj_expected[0], abs=1e-12)
    assert res_both[1].pvalue == pytest.approx(adj_expected[1], abs=1e-12)
    assert res_both[0].label is not None and "(p = " in res_both[0].label
    assert res_both[1].label is not None and "(p = " in res_both[1].label

    spec = json.loads(fig.to_json())
    for ax_spec in spec["axes"]:
        brackets = _extract_bracket_geometry(ax_spec, start_series_idx=1)
        _assert_no_same_tier_overlap(brackets)
        assert len(brackets) == 2
        assert brackets[1][3] > brackets[0][3]

    _assert_svg_pdf_png(
        fig,
        expected_svg_texts=(
            "Mann-Whitney U (Scientific)",
            res_sci[0].label or "",
            res_sci[1].label or "",
            res_both[1].label or "",
        ),
        tmp_path=tmp_path,
        stem="mwu_scientific_both",
    )


# ---------------------------------------------------------------------------
# 5. Long-form DataFrame with hue, overrides, hide_ns, log scale, and guards
# ---------------------------------------------------------------------------


def test_long_form_hue_dodge_overrides_hide_ns_and_log_scale(tmp_path: Path) -> None:
    df = pd.DataFrame(
        {
            "gene": ["A"] * 10 + ["B"] * 10,
            "condition": (["Mock"] * 5 + ["Drug"] * 5) * 2,
            "expr": [
                # Gene A: strong shift (Mock ~ 10, Drug ~ 100)
                9.5,
                10.2,
                10.8,
                9.9,
                10.4,
                95.0,
                105.0,
                98.0,
                102.0,
                110.0,
                # Gene B: non-significant shift (Mock ~ 20, Drug ~ 21)
                19.0,
                20.5,
                21.0,
                19.5,
                20.0,
                20.0,
                21.0,
                21.5,
                19.8,
                20.7,
            ],
        }
    )

    fig, axs = plt.subplots(1, 2, figsize=(10.2, 4.2), theme="dark")

    # Left panel: long-form with hue dodging + log y-scale + hide_ns=True
    axs[0].scatter([0.0, 1.0], [10.0, 110.0])
    axs[0].set_xticks([0.0, 1.0])
    axs[0].set_xticklabels(["A", "B"])
    axs[0].format(
        yscale="log",
        title="Dodged Hue + Log Scale",
        xlabel="Gene ($G$)",
        ylabel="Expression ($E$, TPM)",
    )
    res_hue = axs[0].stat_annotate(
        [(("A", "Mock"), ("A", "Drug")), (("B", "Mock"), ("B", "Drug"))],
        data=df,
        x="gene",
        y="expr",
        hue="condition",
        order=["A", "B"],
        hue_order=["Mock", "Drug"],
        test="welch",
        format="stars",
        hide_ns=True,
    )
    assert len(res_hue) == 2
    assert res_hue[0].x1 < 0.0 and res_hue[0].x2 > 0.0
    assert res_hue[0].label is not None and res_hue[0].label != "ns"
    # Gene B comparison is non-significant and hidden when hide_ns=True
    assert res_hue[1].label is None

    # Right panel: explicit labels, pvalues, explicit y override, and y_start
    axs[1].bar([0.0, 1.0, 2.0], [3.0, 5.0, 4.0], width=0.5)
    axs[1].set_xticks([0.0, 1.0, 2.0])
    axs[1].set_xticklabels(["X", "Y", "Z"])
    axs[1].format(
        title="Explicit Overrides",
        xlabel="Group ($x$)",
        ylabel="Value ($y$)",
    )
    res_ov = axs[1].stat_annotate(
        [(0, 1), (1, 2, "custom", 8.5), {"x1": 0, "x2": 2, "pvalue": 0.003}],
        pvalues={(0, 1): 0.025},
        format="scientific",
        y_start=6.0,
        color="#38bdf8",
    )
    assert len(res_ov) == 3
    assert res_ov[0].label == "p = 0.025"
    assert res_ov[1].label == "custom" and res_ov[1].y == pytest.approx(8.5)
    assert res_ov[2].label == "p = 0.0030"

    spec = json.loads(fig.to_json())
    # Only the significant dodged bracket is emitted on axs[0] (1 scatter + 1 bracket)
    ax0_brackets = _extract_bracket_geometry(spec["axes"][0], start_series_idx=1)
    assert len(ax0_brackets) == 1
    assert spec["axes"][0]["config"]["ylim"][1] > 110.0

    # On axs[1], all 3 brackets emit and explicit y=8.5 is respected
    ax1_brackets = _extract_bracket_geometry(spec["axes"][1], start_series_idx=1)
    assert len(ax1_brackets) == 3
    assert ax1_brackets[1][3] == pytest.approx(8.5, abs=1e-9)
    assert ax1_brackets[0][3] == pytest.approx(6.0, abs=1e-9)

    _assert_svg_pdf_png(
        fig,
        expected_svg_texts=(
            "Dodged Hue + Log Scale",
            "Explicit Overrides",
            "custom",
            "p = 0.025",
        ),
        tmp_path=tmp_path,
        stem="hue_overrides_dark",
    )


def test_stat_annotate_empty_nan_and_validation_errors() -> None:
    fig, ax = plt.subplots(figsize=(4.8, 3.6))
    ax.bar([0.0, 1.0], [2.0, 4.0], width=0.5)

    # Empty pairs -> empty result list, no extra series
    assert ax.stat_annotate([]) == []

    # Sample too small / all-NaN -> skipped cleanly in Rust without panicking
    res_nan = ax.stat_annotate(
        [(0, 1)],
        groups={0: [np.nan], 1: [1.0, 2.0, 3.0]},
        test="welch",
    )
    assert len(res_nan) == 1
    assert res_nan[0].pvalue is None
    assert res_nan[0].label is None
    spec = json.loads(fig.to_json())
    assert len(spec["axes"][0]["series"]) == 1

    # Validation checks
    with pytest.raises(TypeError, match="Plotato Axes"):
        stat_annotate(object(), [(0, 1)], pvalues=[0.05])
    with pytest.raises(ValueError, match="conflicting values"):
        ax.stat_annotate([(0, 1)], pvalues=[0.05], y_start=5.0, y_base=6.0)
    with pytest.raises(ValueError, match="unknown group|cannot resolve group"):
        ax.stat_annotate([("Missing", "Other")], pvalues=[0.05])
    with pytest.raises(ValueError, match="no sample data"):
        ax.stat_annotate([(0, 1)])
    with pytest.raises(ValueError, match="pvalues length"):
        ax.stat_annotate([(0, 1)], pvalues=[0.01, 0.02])
