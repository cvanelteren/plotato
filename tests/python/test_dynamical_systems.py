"""Tests for native Rust dynamical systems primitives and half/split violin plots."""

from __future__ import annotations

import json

import numpy as np
import plotato as plt
import pytest


def test_fixed_points_all_stability_kinds_equilibria_alias_and_dark_theme() -> None:
    fig, axs = plt.subplots(1, 2, figsize=(9.0, 3.8), theme="dark")

    ret = axs[0].fixed_points(
        [-1.0, 0.0, 1.0, 2.0],
        [0.0, 0.0, 0.0, 0.5],
        ["stable", "unstable", "half-stable", "fold"],
        labels=["Sink", "Source", "Saddle", "SN"],
        s=52.0,
        legend="ul",
    )
    assert ret is axs[0]

    # Alias `equilibria` also accepts booleans and numeric stability codes
    ret2 = axs[1].equilibria(
        [0.0, 1.0, 2.0, 3.0],
        [1.0, 0.5, 0.0, -0.5],
        [True, False, 0, 2],
        size=44.0,
        color="#e2e8f0",
    )
    assert ret2 is axs[1]

    spec = json.loads(fig.to_json())
    ax0 = spec["axes"][0]
    # Stable + Unstable + Saddle (bg circle + half circle) + Bifurcation = 5 scatter series
    assert len(ax0["series"]) == 5
    markers = [s["Scatter"]["marker"] for s in ax0["series"]]
    assert markers == ["Circle", "Circle", "Circle", "HalfCircleLeft", "Diamond"]
    assert [a["text"] for a in ax0["annotations"]] == ["Sink", "Source", "Saddle", "SN"]

    # Unstable open circle uses the dark axes background fill color, not white
    unstable_fill = ax0["series"][1]["Scatter"]["color"]
    assert (
        unstable_fill["r"] < 0.3
        and unstable_fill["g"] < 0.3
        and unstable_fill["b"] < 0.3
    )

    svg = fig.to_svg()
    assert "<svg" in svg
    assert "Sink" in svg
    assert "Saddle" in svg
    assert "SN" in svg
    assert "Saddle / half-stable" in svg


def test_bifurcation_zero_gap_midpoints_legend_dedup_and_markers() -> None:
    fig, axs = plt.subplots(1, 2, figsize=(9.6, 3.8))

    # Transcritical-like stability flips: stable -> unstable -> stable
    r = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0])
    x_star = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0])
    stable = np.array([True, True, False, False, True, True])

    ret = axs[0].bifurcation(r, x_star, stable, color="#1e293b", lw=2.2, legend="ul")
    assert ret is axs[0]

    # Second panel with mark_bifurcations=False and custom unstable styling
    axs[1].bifurcation(
        r,
        x_star,
        stable,
        color="#2563eb",
        unstable_color="#dc2626",
        unstable_ls=":",
        mark_bifurcations=False,
        label="Upper branch",
        unstable_label="Unstable branch",
        legend="ul",
    )

    spec = json.loads(fig.to_json())
    ax0_series = spec["axes"][0]["series"]
    # 3 branch Line runs + 1 Bifurcation Diamond Scatter
    assert len(ax0_series) == 4
    lines = [s["Line"] for s in ax0_series if "Line" in s]
    assert len(lines) == 3
    # Zero-gap midpoints at 1.5 and 3.5
    assert lines[0]["x"][-1] == pytest.approx(1.5)
    assert lines[1]["x"][0] == pytest.approx(1.5)
    assert lines[1]["x"][-1] == pytest.approx(3.5)
    assert lines[2]["x"][0] == pytest.approx(3.5)
    assert lines[0]["linestyle"] == "Solid"
    assert lines[1]["linestyle"] == "Dashed"
    assert lines[2]["linestyle"] == "Solid"
    # Legend labels must not duplicate across multiple stable runs
    assert [ln["label"] for ln in lines] == ["Stable", "Unstable", None]

    # mark_bifurcations=False emits only lines
    ax1_series = spec["axes"][1]["series"]
    assert all("Line" in s for s in ax1_series)
    assert ax1_series[0]["Line"]["label"] == "Upper branch"
    assert ax1_series[1]["Line"]["linestyle"] == "Dotted"

    svg = fig.to_svg()
    assert "Upper branch" in svg
    assert "Unstable branch" in svg


def test_trajectory_nan_splitting_arrows_and_endpoints_across_backends() -> None:
    fig, ax = plt.subplots(figsize=(5.4, 4.0))

    # Spiral trajectory with a NaN jump in the middle and unequal x/y scales
    t = np.linspace(0.0, 3.0 * np.pi, 120)
    x = 100.0 * np.exp(-0.15 * t) * np.cos(t)
    y = 0.01 * np.exp(-0.15 * t) * np.sin(t)
    x_nan = np.concatenate([x[:60], [np.nan], x[60:]])
    y_nan = np.concatenate([y[:60], [np.nan], y[60:]])

    ret = ax.trajectory(
        x_nan,
        y_nan,
        color="#2b5b84",
        lw=1.8,
        arrow_positions=[0.2, 0.5, 0.8],
        arrow_size=7.5,
        start_marker=True,
        end_marker=True,
        label="Damped spiral",
        legend="ur",
    )
    assert ret is ax

    spec = json.loads(fig.to_json())
    ax_spec = spec["axes"][0]
    # 2 NaN-split line segments + start scatter + end scatter
    assert len(ax_spec["series"]) == 4
    lines = [s["Line"] for s in ax_spec["series"] if "Line" in s]
    assert [ln["label"] for ln in lines] == ["Damped spiral", None]
    assert len(ax_spec["patches"]) == 3
    for patch in ax_spec["patches"]:
        assert "Arrow" in patch
        assert patch["Arrow"]["linewidth"] == 0.0
        assert patch["Arrow"]["head_length"] == pytest.approx(7.5)

    svg = fig.to_svg()
    pdf = fig.to_pdf()
    png = fig.to_png(dpi=96.0, backend="cpu")
    typst = fig.to_typst()
    html = fig.to_html()
    assert "<svg" in svg and "Damped spiral" in svg
    assert pdf.startswith(b"%PDF-")
    assert png[:8] == b"\x89PNG\r\n\x1a\n"
    assert "#set page(" in typst
    assert "<!doctype html>" in html.lower() or "<svg" in html.lower()


def test_dynamical_systems_input_validation() -> None:
    _fig, ax = plt.subplots()
    with pytest.raises(ValueError):
        ax.fixed_points([0.0, 1.0], [0.0], ["stable", "unstable"])
    with pytest.raises(ValueError):
        ax.fixed_points([0.0], [0.0], ["not_a_stability"])
    with pytest.raises(ValueError):
        ax.bifurcation([0.0, 1.0], [0.0, 1.0], [True])
    with pytest.raises(ValueError):
        ax.trajectory([0.0, 1.0], [0.0])


def test_half_and_split_violins() -> None:
    rng = np.random.default_rng(7)
    g1 = rng.normal(0.0, 0.9, size=80)
    g2 = rng.normal(1.2, 1.1, size=80)
    g3 = rng.normal(-0.5, 0.7, size=80)

    fig, axs = plt.subplots(1, 3, figsize=(11.5, 3.8))

    # 1. Vertical half violins (low & high sides)
    axs[0].violinplot([g1, g2], positions=[1.0, 2.0], side="low", color="#2b5b84")
    axs[0].violinplot([g2, g3], positions=[1.0, 2.0], side="high", color="#d95f2b")
    axs[0].format(title="Half Violins", xlabel="Group", ylabel="Value")

    # 2. Horizontal half violin
    axs[1].violinh([g1, g2], side="high", labels=["A", "B"])
    axs[1].format(title="Horizontal Half Violin")

    # 3. Split grouped violin via data= + hue= + split=True
    n = 40
    data = {
        "cat": ["Ctrl"] * (2 * n) + ["Treat"] * (2 * n),
        "val": np.concatenate(
            [
                rng.normal(0.0, 0.8, n),
                rng.normal(0.9, 0.9, n),
                rng.normal(1.5, 0.7, n),
                rng.normal(2.4, 1.0, n),
            ]
        ),
        "arm": (["Pre"] * n + ["Post"] * n) * 2,
    }
    axs[2].violinplot(data=data, x="cat", y="val", hue="arm", split=True)
    axs[2].legend(loc="ul")
    axs[2].format(title="Split Violins")

    spec = json.loads(fig.to_json())
    # Verify half-violin side metadata survived into SeriesSpec::ViolinPlot
    v0_low = spec["axes"][0]["series"][0]["ViolinPlot"]
    v0_high = spec["axes"][0]["series"][1]["ViolinPlot"]
    assert v0_low["side"] == "low"
    assert v0_high["side"] == "high"

    v1 = spec["axes"][1]["series"][0]["ViolinPlot"]
    assert v1["horizontal"] is True
    assert v1["side"] == "high"

    # Split grouped violin emits Low and High sides sharing the same category positions
    split_violins = [
        s["ViolinPlot"] for s in spec["axes"][2]["series"] if "ViolinPlot" in s
    ]
    assert len(split_violins) == 2
    assert {v["side"] for v in split_violins} == {"low", "high"}
    assert split_violins[0]["positions"] == split_violins[1]["positions"]

    svg = fig.to_svg()
    pdf = fig.to_pdf()
    png = fig.to_png(dpi=96.0, backend="cpu")
    assert "<svg" in svg
    assert "Half Violins" in svg
    assert "Split Violins" in svg
    assert pdf.startswith(b"%PDF-")
    assert png[:8] == b"\x89PNG\r\n\x1a\n"
