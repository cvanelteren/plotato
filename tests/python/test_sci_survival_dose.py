"""Tests for Kaplan-Meier survival curves, log-rank test, risk table, and 4PL Hill dose-response."""

from __future__ import annotations

import json
import math
import statistics
import struct
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotato as plt
import plotato.bio as bio
import pytest

_FORBIDDEN_DOTS = ("\u00b7", "\u2022", "\u25cf")  # ·, •, ●


def _assert_no_forbidden_dots(text: str, *, context: str = "") -> None:
    for dot in _FORBIDDEN_DOTS:
        assert dot not in text, (
            f"Forbidden dot {dot!r} found in {context or 'text'}: {text!r}"
        )


def _collect_spec_texts(node: Any) -> list[str]:
    texts: list[str] = []
    if isinstance(node, dict):
        for k, v in node.items():
            if k in (
                "text",
                "title",
                "ltitle",
                "rtitle",
                "xlabel",
                "ylabel",
                "label",
            ) and isinstance(v, str):
                texts.append(v)
            elif k in ("xticklabels", "yticklabels") and isinstance(v, list):
                texts.extend(str(item) for item in v if isinstance(item, str))
            else:
                texts.extend(_collect_spec_texts(v))
    elif isinstance(node, list):
        for item in node:
            texts.extend(_collect_spec_texts(item))
    return texts


def _assert_valid_png(data: bytes) -> None:
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    assert len(data) > 512
    # PNG IHDR chunk starts at byte 8: length(4), b"IHDR"(4), width(4), height(4)
    assert data[12:16] == b"IHDR"
    width, height = struct.unpack(">II", data[16:24])
    assert width > 0 and height > 0


def _assert_valid_pdf(data: bytes) -> None:
    assert data.startswith(b"%PDF-")
    assert len(data) > 512
    assert b"%%EOF" in data[-128:]


# ---------------------------------------------------------------------------
# Kaplan-Meier Exact Values, Greenwood CI, Censoring Ticks, Median
# ---------------------------------------------------------------------------


def test_kaplan_meier_exact_survival_greenwood_ci_and_censoring() -> None:
    # Hand-calculated cohort:
    # (2, E), (3, C), (5, E), (5, E), (7, C), (9, E)
    # t=0: S=1.0
    # t=2: n=6, d=1 -> S=5/6, G=1/(6*5)=1/30
    # t=3: n=5, c=1 -> S=5/6 (censored), n->4
    # t=5: n=4, d=2 -> S=(5/6)*(2/4)=5/12, G=1/30 + 2/(4*2)=17/60
    # t=7: n=2, c=1 -> S=5/12 (censored), n->1
    # t=9: n=1, d=1 -> S=0.0
    times = [5.0, 2.0, 9.0, 3.0, 7.0, 5.0]
    events = [True, True, True, False, False, True]

    km = bio.compute_kaplan_meier(times, events, alpha_ci=0.05)

    assert km["times"] == pytest.approx([0.0, 2.0, 3.0, 5.0, 7.0, 9.0], abs=1e-12)
    expected_s = [1.0, 5.0 / 6.0, 5.0 / 6.0, 5.0 / 12.0, 5.0 / 12.0, 0.0]
    assert km["survival"] == pytest.approx(expected_s, abs=1e-12)

    # Exact Greenwood complementary log-log 95% CI at t=5.0 (index 3)
    s5 = 5.0 / 12.0
    g5 = 1.0 / 30.0 + 1.0 / 4.0
    z95 = statistics.NormalDist().inv_cdf(0.975)
    se_ll = math.sqrt(g5) / abs(math.log(s5))
    expected_lo5 = s5 ** math.exp(z95 * se_ll)
    expected_hi5 = s5 ** math.exp(-z95 * se_ll)
    assert km["ci_low"][3] == pytest.approx(expected_lo5, abs=1e-9)
    assert km["ci_high"][3] == pytest.approx(expected_hi5, abs=1e-9)

    # Tighter alpha_ci=0.10 (90% CI) must be strictly narrower than 95% CI at t=5.0
    km90 = bio.compute_kaplan_meier(times, events, alpha_ci=0.10)
    assert km90["ci_low"][3] > km["ci_low"][3]
    assert km90["ci_high"][3] < km["ci_high"][3]

    # Pointwise [0, 1] and containment bounds everywhere
    for s_val, lo, hi in zip(km["survival"], km["ci_low"], km["ci_high"]):
        assert 0.0 <= lo <= s_val + 1e-12
        assert s_val - 1e-12 <= hi <= 1.0

    # Exact censoring tick coordinates and median survival
    assert km["censored_times"] == pytest.approx([3.0, 7.0], abs=1e-12)
    assert km["censored_survival"] == pytest.approx([5.0 / 6.0, 5.0 / 12.0], abs=1e-12)
    assert km["median_survival"] == pytest.approx(5.0, abs=1e-12)


def test_kaplan_meier_all_censored_and_string_events() -> None:
    km_cens = bio.compute_kaplan_meier([1.0, 3.0, 5.0], ["censor", "alive", "0"])
    assert km_cens["median_survival"] is None
    assert km_cens["survival"] == pytest.approx([1.0, 1.0, 1.0, 1.0])
    assert km_cens["censored_times"] == pytest.approx([1.0, 3.0, 5.0])
    assert km_cens["censored_survival"] == pytest.approx([1.0, 1.0, 1.0])


def test_kaplan_meier_plot_primitives_and_toggles() -> None:
    times = [5.0, 2.0, 9.0, 3.0, 7.0, 5.0]
    events = [1, 1, 1, 0, 0, 1]

    fig, axs = plt.subplots(1, 2, figsize=(9.0, 3.8))
    res_full = axs[0].kaplan_meier(
        times,
        events,
        label="Cohort A",
        ci=True,
        censor_markers=True,
        median=True,
        legend="ur",
    )
    res_bare = axs[1].kaplan_meier(
        times,
        events,
        label="Cohort A",
        ci=False,
        censor_markers=False,
        median=False,
    )

    assert res_full.fig is fig
    assert res_full.ax is axs[0]
    assert res_full.log_rank_pvalue is None
    assert res_full.curves[0]["survival"] == pytest.approx(
        [1.0, 5.0 / 6.0, 5.0 / 6.0, 5.0 / 12.0, 5.0 / 12.0, 0.0], abs=1e-12
    )

    spec = json.loads(fig.to_json())
    ax0 = spec["axes"][0]
    ax1 = spec["axes"][1]

    # Full panel: FillBetween CI band, post-step Line, median Dashed lines, Plus censoring ticks
    assert any("FillBetween" in s for s in ax0["series"])
    step_lines = [
        s["Line"] for s in ax0["series"] if "Line" in s and s["Line"]["step"] == "Post"
    ]
    assert len(step_lines) == 1
    assert step_lines[0]["x"] == pytest.approx([0.0, 2.0, 3.0, 5.0, 7.0, 9.0])
    assert step_lines[0]["y"] == pytest.approx(
        [1.0, 5.0 / 6.0, 5.0 / 6.0, 5.0 / 12.0, 5.0 / 12.0, 0.0]
    )

    dashed_lines = [
        s["Line"]
        for s in ax0["series"]
        if "Line" in s and s["Line"]["linestyle"] == "Dashed"
    ]
    assert len(dashed_lines) == 2  # shared y=0.5 ref + median drop line at x=5.0

    censor_scatters = [
        s["Scatter"]
        for s in ax0["series"]
        if "Scatter" in s and s["Scatter"]["marker"] == "Plus"
    ]
    assert len(censor_scatters) == 1
    assert censor_scatters[0]["x"] == pytest.approx([3.0, 7.0])
    assert censor_scatters[0]["y"] == pytest.approx([5.0 / 6.0, 5.0 / 12.0])

    # Standing axis label conventions
    assert ax0["config"]["xlabel"] == "Time ($t$)"
    assert ax0["config"]["ylabel"] == "Survival probability ($S(t)$)"

    # Bare panel: only the single post-step curve line
    assert len(ax1["series"]) == 1
    assert ax1["series"][0]["Line"]["step"] == "Post"
    assert res_bare.curves[0]["median_survival"] == pytest.approx(5.0)


# ---------------------------------------------------------------------------
# Log-Rank Test & Risk Table
# ---------------------------------------------------------------------------


def test_logrank_test_exact_and_multi_group() -> None:
    t_a = [1.0, 2.0, 3.0, 4.0]
    e_a = [True, True, True, True]
    t_b = [5.0, 6.0, 7.0, 8.0]
    e_b = [True, True, True, True]

    res = bio.logrank_test([(t_a, e_a), (t_b, e_b)])
    assert res is not None
    chi2, pval = res
    assert chi2 == pytest.approx(7.3444068, abs=1e-4)
    assert pval < 0.01

    # Identical cohorts yield chi2 == 0, p == 1
    same = bio.logrank_test({"A": (t_a, e_a), "B": (t_a, e_a)})
    assert same is not None
    assert same[0] == pytest.approx(0.0, abs=1e-12)
    assert same[1] == pytest.approx(1.0, abs=1e-12)

    # 3-group separated hazards
    t_c = [10.0, 11.0, 12.0, 13.0]
    e_c = [True, True, True, True]
    res3 = bio.logrank_test([(t_a, e_a), (t_b, e_b), (t_c, e_c)])
    assert res3 is not None
    assert res3[0] > 10.0
    assert res3[1] < 0.01

    # Degenerate inputs return None
    assert bio.logrank_test([(t_a, e_a)]) is None
    assert bio.logrank_test([([1.0], [False]), ([2.0], [False])]) is None


def test_number_at_risk_and_aligned_risk_table_from_dataframe() -> None:
    counts = bio.compute_number_at_risk(
        [1.0, 2.5, 5.0, 5.0, 8.0, float("nan"), 12.0],
        [0.0, 2.5, 5.0, 6.0, 12.0, 15.0],
    )
    assert counts == [6, 5, 4, 2, 1, 0]

    df = pd.DataFrame(
        {
            "time": [2.0, 4.0, 5.0, 6.0, 8.0, 6.0, 9.0, 12.0, 14.0, 16.0],
            "event": [1, 1, 0, 1, 1, 1, 0, 1, 1, 0],
            "arm": ["Control"] * 5 + ["Treatment"] * 5,
        }
    )
    eval_times = [0.0, 4.0, 8.0, 12.0, 16.0]
    res = plt.kaplan_meier(
        df,
        time="time",
        event="event",
        group="arm",
        risk_table=True,
        risk_table_times=eval_times,
        xlabel="Follow-up time ($t$, months)",
        title="Kaplan-Meier Survival",
    )

    # Tuple unpacking & mapping-style access
    fig_u, ax_u = res
    assert fig_u is res.fig
    assert ax_u is res.ax
    assert res.risk_ax is not None
    assert res.group_names == ["Control", "Treatment"]
    assert res.eval_times == pytest.approx(eval_times)
    assert res.at_risk_counts == [
        [5, 4, 1, 0, 0],
        [5, 5, 4, 3, 1],
    ]

    expected_chi2, expected_p = bio.logrank_test(
        [
            (
                df.loc[df["arm"] == "Control", "time"],
                df.loc[df["arm"] == "Control", "event"],
            ),
            (
                df.loc[df["arm"] == "Treatment", "time"],
                df.loc[df["arm"] == "Treatment", "event"],
            ),
        ]
    )
    assert res["log_rank_chi2"] == pytest.approx(expected_chi2, rel=1e-10)
    assert res["log_rank_pvalue"] == pytest.approx(expected_p, rel=1e-10)

    spec = json.loads(res.fig.to_json())
    ax0 = spec["axes"][0]
    assert len(ax0["annotations"]) == 1
    badge_text = ax0["annotations"][0]["text"]
    assert "Log-rank" in badge_text
    assert "\\chi^2" in badge_text

    # Risk table lives as a bottom panel attached to ax0
    assert len(ax0["panels"]) == 1
    risk_panel = ax0["panels"][0]
    assert risk_panel["side"] == "Bottom"
    risk_spec = risk_panel["axes"]
    assert risk_spec["config"]["ltitle"] == "Number at risk"
    assert risk_spec["config"]["xlabel"] == "Follow-up time ($t$, months)"
    assert risk_spec["config"]["yticklabels"] == ["Treatment", "Control"]
    assert risk_spec["config"]["spines"] == {
        "left": False,
        "right": False,
        "top": False,
        "bottom": False,
    }
    assert len(risk_spec["annotations"]) == len(res.group_names) * len(eval_times)

    # Verify exact row-by-row annotation coordinates and counts
    by_coord = {
        (round(a["x"], 6), round(a["y"], 6)): a["text"]
        for a in risk_spec["annotations"]
    }
    for col_idx, t_val in enumerate(eval_times):
        assert by_coord[(round(t_val, 6), 1.0)] == str(res.at_risk_counts[0][col_idx])
        assert by_coord[(round(t_val, 6), 0.0)] == str(res.at_risk_counts[1][col_idx])

    for txt in _collect_spec_texts(spec):
        _assert_no_forbidden_dots(txt, context="KM spec")

    # logrank=False suppresses badge while still computing summary fields
    fig_nl, ax_nl = plt.subplots()
    res_nl = ax_nl.kaplan_meier(
        [("A", [1.0, 2.0, 3.0], [1, 1, 1]), ("B", [4.0, 5.0, 6.0], [1, 1, 1])],
        logrank=False,
    )
    assert res_nl.log_rank_pvalue is not None
    nl_spec = json.loads(fig_nl.to_json())
    assert nl_spec["axes"][0]["annotations"] == []


# ---------------------------------------------------------------------------
# 4PL Hill IC50 / EC50 Recovery & Dose-Response Plotting
# ---------------------------------------------------------------------------


def test_fit_hill_4pl_recovers_inhibitory_and_agonist_ic50() -> None:
    # 1. Inhibitory curve with 3 replicates per dose and deterministic noise
    true_bottom = 8.0
    true_top = 96.0
    true_ic50 = 2.5e-6
    true_slope = 1.65

    log_doses = np.linspace(-9.0, -3.0, 9)
    noise = (-0.35, 0.0, 0.35)
    doses: list[float] = []
    responses: list[float] = []
    for u in log_doses:
        d = 10.0**u
        clean = true_bottom + (true_top - true_bottom) / (
            1.0 + (d / true_ic50) ** true_slope
        )
        for eps in noise:
            doses.append(d)
            responses.append(clean + eps)

    fit = bio.fit_hill_4pl(doses, responses)
    assert fit.bottom == pytest.approx(true_bottom, rel=0.01)
    assert fit.top == pytest.approx(true_top, rel=0.01)
    assert fit.ic50 == pytest.approx(true_ic50, rel=0.01)
    assert fit.hill_slope == pytest.approx(true_slope, rel=0.01)
    assert fit.r_squared > 0.999

    # Predict midpoint at IC50 and NaN outside positive finite domain
    mid = fit.predict(fit.ic50)
    assert mid == pytest.approx(0.5 * (fit.bottom + fit.top), rel=1e-6)
    pred_arr = fit.predict(np.array([0.0, -1.0, float("nan"), fit.ic50]))
    assert np.isnan(pred_arr[0]) and np.isnan(pred_arr[1]) and np.isnan(pred_arr[2])
    assert pred_arr[3] == pytest.approx(mid, rel=1e-6)

    # 2. Stimulatory / agonist curve (negative hill_slope, canonical bottom <= top)
    ag_bottom = 12.0
    ag_top = 120.0
    ag_ec50 = 15.0
    ag_slope = -1.4
    ag_doses = np.logspace(-1.0, 3.0, 9)
    ag_responses = ag_bottom + (ag_top - ag_bottom) / (
        1.0 + (ag_doses / ag_ec50) ** ag_slope
    )
    ag_fit = bio.fit_hill_4pl(ag_doses, ag_responses)
    assert ag_fit.bottom <= ag_fit.top
    assert ag_fit.bottom == pytest.approx(ag_bottom, rel=0.01)
    assert ag_fit.top == pytest.approx(ag_top, rel=0.01)
    assert ag_fit.ic50 == pytest.approx(ag_ec50, rel=0.01)
    assert ag_fit.hill_slope == pytest.approx(ag_slope, rel=0.01)
    assert ag_fit.r_squared > 0.9999


def test_dose_response_multi_curve_sem_and_spec_nodes() -> None:
    d_grid = np.logspace(-3, 2, 8)
    offsets = np.array([-1.2, 0.0, 1.2])
    rows: list[dict[str, Any]] = []
    specs = [
        ("Compound A", 0.45, 1.5, 6.0, 98.0),
        ("Compound B", 4.2, 1.1, 10.0, 92.0),
    ]
    for name, ic50, slope, bot, top in specs:
        for d in d_grid:
            y_clean = bot + (top - bot) / (1.0 + (d / ic50) ** slope)
            for eps in offsets:
                rows.append(
                    {"dose": float(d), "resp": float(y_clean + eps), "drug": name}
                )
    df = pd.DataFrame(rows)

    fig, axs = plt.subplots(1, 2, figsize=(10.5, 4.0))
    res_sd = bio.dose_response(
        axs[0],
        "dose",
        "resp",
        data=df,
        group="drug",
        dose_unit="nM",
        error_type="sd",
        curve_points=120,
        legend="ur",
    )
    res_sem = axs[1].dose_response(
        "dose",
        "resp",
        data=df,
        group="drug",
        dose_unit="nM",
        error_type="sem",
        show_ic50=False,
    )

    assert len(res_sd) == 2
    assert res_sd[0].ic50 == pytest.approx(0.45, rel=0.01)
    assert res_sd[1]["ic50"] == pytest.approx(4.2, rel=0.01)
    assert res_sd.ic50s == pytest.approx([0.45, 4.2], rel=0.01)
    assert res_sem[0].ic50 == pytest.approx(res_sd[0].ic50, rel=1e-9)

    spec = json.loads(fig.to_json())
    ax0 = spec["axes"][0]
    ax1 = spec["axes"][1]

    assert ax0["config"]["xscale"] == {"Log": {"base": 10.0}}
    assert ax0["config"]["xlabel"] == "Concentration ($c$, nM)"
    assert ax0["config"]["ylabel"] == "Response ($y$)"

    # Replicate scatter, ErrorBar, fitted Line (120 pts), and dashed IC50 drop lines
    assert len([s for s in ax0["series"] if "Scatter" in s]) == 2
    eb0 = [s["ErrorBar"] for s in ax0["series"] if "ErrorBar" in s]
    eb1 = [s["ErrorBar"] for s in ax1["series"] if "ErrorBar" in s]
    assert len(eb0) == 2 and len(eb1) == 2
    # SEM = SD / sqrt(3)
    assert np.allclose(eb1[0]["yerr"], np.asarray(eb0[0]["yerr"]) / math.sqrt(3.0))

    solid_fits = [
        s["Line"]
        for s in ax0["series"]
        if "Line" in s and s["Line"]["linestyle"] == "Solid"
    ]
    dashed_ic50 = [
        s["Line"]
        for s in ax0["series"]
        if "Line" in s and s["Line"]["linestyle"] == "Dashed"
    ]
    assert len(solid_fits) == 2
    assert all(len(ln["x"]) == 120 for ln in solid_fits)
    assert len(dashed_ic50) == 2
    assert dashed_ic50[0]["x"][1] == pytest.approx(res_sd[0].ic50, rel=1e-9)

    # show_ic50=False suppresses both drop lines and badge
    assert len(ax0["annotations"]) == 1
    assert "IC$_{50}$" in ax0["annotations"][0]["text"]
    assert ax1["annotations"] == []
    assert not any(
        "Line" in s and s["Line"]["linestyle"] == "Dashed" for s in ax1["series"]
    )

    for txt in _collect_spec_texts(spec):
        _assert_no_forbidden_dots(txt, context="DoseResponse spec")


# ---------------------------------------------------------------------------
# Cross-Backend Rendering (SVG / PDF / PNG)
# ---------------------------------------------------------------------------


def test_survival_and_dose_response_render_across_svg_pdf_png(tmp_path: Path) -> None:
    # 1. Kaplan-Meier with CI, censoring ticks, log-rank badge, and risk table
    km_res = plt.kaplan_meier(
        [
            ("Control", [2.0, 4.0, 5.0, 6.0, 8.0, 10.0], [1, 1, 0, 1, 1, 1]),
            ("Treatment", [6.0, 9.0, 12.0, 14.0, 16.0, 18.0], [1, 0, 1, 1, 0, 1]),
        ],
        risk_table=True,
        risk_table_times=[0.0, 5.0, 10.0, 15.0],
        title="Survival Cohort Comparison",
        figsize=(6.4, 4.8),
    )

    km_svg = km_res.fig.to_svg()
    km_pdf = km_res.fig.to_pdf()
    km_png = km_res.fig.to_png(dpi=96.0, backend="cpu")

    assert "<svg" in km_svg and "</svg>" in km_svg
    assert "Survival Cohort Comparison" in km_svg
    assert "Number at risk" in km_svg
    assert "Log-rank" in km_svg
    assert "Control" in km_svg and "Treatment" in km_svg
    _assert_no_forbidden_dots(km_svg, context="KM SVG")
    _assert_valid_pdf(km_pdf)
    _assert_valid_png(km_png)

    # 2. 4PL Hill Dose-Response with inhibitory + agonist curves
    d = np.logspace(-2, 3, 7)
    y_inh = 5.0 + 95.0 / (1.0 + (d / 2.0) ** 1.4)
    y_ago = 10.0 + 80.0 / (1.0 + (d / 12.0) ** -1.3)
    dr_res = bio.dose_response(
        None,
        curves=[
            ("Inhibitor X", d, y_inh),
            ("Agonist Y", d, y_ago),
        ],
        dose_unit="uM",
        title="Dose-Response 4PL Fit",
        figsize=(6.2, 4.4),
    )
    assert dr_res[0].ic50 == pytest.approx(2.0, rel=1e-3)
    assert dr_res[1].ic50 == pytest.approx(12.0, rel=1e-3)

    dr_svg = dr_res.fig.to_svg()
    dr_pdf = dr_res.fig.to_pdf()
    dr_png = dr_res.fig.to_png(dpi=96.0, backend="cpu")

    assert "<svg" in dr_svg and "</svg>" in dr_svg
    assert "Dose-Response 4PL Fit" in dr_svg
    assert "Inhibitor X" in dr_svg and "Agonist Y" in dr_svg
    assert "Concentration" in dr_svg
    _assert_no_forbidden_dots(dr_svg, context="DoseResponse SVG")
    _assert_valid_pdf(dr_pdf)
    _assert_valid_png(dr_png)

    # Also verify savefig across all three extensions
    for ext in ("svg", "pdf", "png"):
        km_out = tmp_path / f"km.{ext}"
        dr_out = tmp_path / f"dr.{ext}"
        km_res.fig.savefig(str(km_out))
        dr_res.fig.savefig(str(dr_out))
        assert km_out.exists() and km_out.stat().st_size > 512
        assert dr_out.exists() and dr_out.stat().st_size > 512


# ---------------------------------------------------------------------------
# Input Validation & Edge Cases
# ---------------------------------------------------------------------------


def test_survival_and_dose_validation_errors() -> None:
    with pytest.raises(ValueError):
        bio.compute_kaplan_meier([], [])
    with pytest.raises(ValueError):
        bio.compute_kaplan_meier([1.0], [True, False])
    with pytest.raises(ValueError):
        bio.compute_kaplan_meier([-1.0, 2.0], [True, True])
    with pytest.raises(ValueError):
        bio.compute_kaplan_meier([float("nan"), float("inf")], [True, True])
    with pytest.raises(ValueError):
        bio.compute_kaplan_meier([1.0, 2.0], [True, False], alpha_ci=0.0)

    with pytest.raises(ValueError):
        bio.fit_hill_4pl([1.0, 2.0], [10.0, 5.0])
    with pytest.raises(ValueError):
        bio.fit_hill_4pl([1.0, 1.0, 1.0, 1.0], [1.0, 2.0, 3.0, 4.0])
    with pytest.raises(ValueError):
        bio.fit_hill_4pl([-1.0, 0.0, float("nan"), 1.0], [1.0, 2.0, 3.0, 4.0])

    _fig, ax = plt.subplots()
    with pytest.raises(ValueError):
        ax.dose_response([1.0, 2.0, 4.0, 8.0], [10.0, 8.0, 4.0, 2.0], error_type="iqr")
    with pytest.raises(ValueError):
        ax.dose_response([1.0, 2.0, 4.0, 8.0], [10.0, 8.0, 4.0, 2.0], curve_points=4)
