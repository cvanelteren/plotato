"""Tests for native Rust scientific-publication statistical plots (volcano, forest, qqplot, bland_altman)."""

from __future__ import annotations

import json

import numpy as np
import plotato as plt
import pytest


def test_volcano_partitions_thresholds_callouts_and_legend() -> None:
    fig, ax = plt.subplots(figsize=(4.8, 3.6))
    fc = np.array([-2.8, -1.5, -0.4, 0.2, 1.4, 3.1, np.nan, 2.0])
    pvals = np.array([1e-9, 0.01, 0.001, 0.8, 0.02, 0.0, 0.01, 0.5])
    genes = ["TP53", "BRCA1", "ACTB", "GAPDH", "EGFR", "HER2", "BAD", "MYC"]

    ret = ax.volcano(
        fc,
        pvals,
        labels=genes,
        fc_thresh=1.0,
        p_thresh=0.05,
        top_n_labels=3,
        legend="ul",
    )
    assert ret is ax

    spec = json.loads(fig.to_json())
    ax_spec = spec["axes"][0]
    assert len(ax_spec["series"]) == 3
    assert ax_spec["config"]["xlabel"] == "log2 Fold Change"
    assert ax_spec["config"]["ylabel"] == "-log10(p-value)"
    assert len(ax_spec["patches"]) == 3
    assert [a["text"] for a in ax_spec["annotations"]] == ["HER2", "TP53", "BRCA1"]

    svg = fig.to_svg()
    assert "<svg" in svg
    assert "HER2" in svg
    assert "TP53" in svg
    assert "Up" in svg
    assert "Down" in svg


def test_forest_whiskers_weights_pooled_diamond_and_ci_text() -> None:
    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    labels = ["Smith 2021", "Patel 2022", "Chen 2023"]
    estimates = [1.42, 1.18, 1.65]
    ci_low = [1.10, 0.92, 1.20]
    ci_high = [1.74, 1.51, 2.25]
    weights = [12.0, 28.0, 8.0]

    ret = ax.forest(
        labels,
        estimates,
        ci_low,
        ci_high,
        weights=weights,
        null_value=1.0,
        show_pooled=True,
        pooled_label="Overall OR",
        xlabel="Odds Ratio (95% CI)",
    )
    assert ret is ax

    spec = json.loads(fig.to_json())
    ax_spec = spec["axes"][0]
    assert ax_spec["config"]["yticklabels"] == [
        "Smith 2021",
        "Patel 2022",
        "Chen 2023",
        "Overall OR",
    ]
    assert len(ax_spec["annotations"]) == 4
    assert ax_spec["annotations"][0]["text"] == "1.42 [1.10, 1.74]"

    svg = fig.to_svg()
    assert "Smith 2021" in svg
    assert "Overall OR" in svg
    assert "1.42 [1.10, 1.74]" in svg


def test_qqplot_quartile_ols_and_confidence_band() -> None:
    rng = np.random.default_rng(42)
    samples = rng.normal(loc=5.0, scale=2.0, size=60)

    fig, axs = plt.subplots(1, 2, figsize=(8.0, 3.6))
    axs[0].qqplot(samples, quartile_line=True, show_ci=True, legend="ul")
    axs[1].qqplot(samples, quartile_line=False, show_ci=False)

    spec = json.loads(fig.to_json())
    assert len(spec["axes"][0]["series"]) == 3  # FillBetween + Line + Scatter
    assert len(spec["axes"][1]["series"]) == 2  # Line + Scatter
    assert spec["axes"][0]["config"]["xlabel"] == "Theoretical Quantiles"
    assert spec["axes"][0]["config"]["ylabel"] == "Sample Quantiles"

    svg = fig.to_svg()
    assert "Theoretical Quantiles" in svg
    assert "Sample Quantiles" in svg


def test_bland_altman_bias_loa_band_and_annotations() -> None:
    fig, ax = plt.subplots(figsize=(5.0, 3.6), theme="dark")
    m1 = np.array([10.2, 12.5, 14.1, 16.0, 18.4, 20.1, 22.3, 24.0])
    m2 = np.array([9.8, 12.0, 14.3, 15.2, 17.9, 19.6, 21.5, 23.4])

    ret = ax.bland_altman(m1, m2, loa_sd=1.96, show_band=True, show_annotations=True)
    assert ret is ax

    spec = json.loads(fig.to_json())
    ax_spec = spec["axes"][0]
    assert len(ax_spec["series"]) == 1
    assert len(ax_spec["patches"]) == 4  # HSpan + 3 HLines
    assert len(ax_spec["annotations"]) == 3
    assert ax_spec["annotations"][0]["text"].startswith("Mean:")
    assert ax_spec["annotations"][1]["text"].startswith("+1.96 SD:")
    assert ax_spec["annotations"][2]["text"].startswith("-1.96 SD:")

    svg = fig.to_svg()
    pdf = fig.to_pdf()
    html = fig.to_html()
    assert "Mean:" in svg
    assert pdf.startswith(b"%PDF-")
    assert "<!doctype html>" in html.lower() or "<svg" in html.lower()


def test_stat_plots_input_validation() -> None:
    _fig, ax = plt.subplots()
    with pytest.raises(ValueError):
        ax.volcano([1.0, 2.0], [0.05])
    with pytest.raises(ValueError):
        ax.forest(["A", "B"], [1.0], [0.5], [1.5])
    with pytest.raises(ValueError):
        ax.qqplot([1.0])
    with pytest.raises(ValueError):
        ax.bland_altman([1.0, 2.0], [1.0])
