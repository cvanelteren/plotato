"""Tests for pure-Rust Raincloud and Ridgeline (Joy) distribution plots."""

from __future__ import annotations

import numpy as np
import pytest

import plotato as uplt


def _sample_groups(seed: int = 7) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    return {
        "Baseline": rng.normal(0.0, 0.9, 64),
        "Low Dose": rng.normal(1.6, 0.75, 64),
        "High Dose": rng.normal(3.1, 1.05, 64),
    }


def test_raincloud_dict_list_2d_and_vertical() -> None:
    groups_dict = _sample_groups(11)
    groups_list = list(groups_dict.values())
    groups_2d = np.column_stack(groups_list)

    fig, axs = uplt.subplots(ncols=4, share=False, figsize=(14.0, 3.8))
    axs[0].raincloud(groups_dict, show_means=True)
    axs[0].format(title="Dict (Horiz)", xlabel="Value")

    axs[1].raincloud(
        groups_list,
        labels=["A", "B", "C"],
        horizontal=False,
        colors=["#2b5b84", "#c85a32", "#2a7b76"],
    )
    axs[1].format(title="List (Vert)", ylabel="Value")

    axs[2].raincloud(groups_2d, labels=["C0", "C1", "C2"], show_box=False)
    axs[2].format(title="2D Array")

    axs[3].raincloud(
        groups_list,
        labels=["X", "Y", "Z"],
        orientation="v",
        show_points=True,
        seed=42,
    )
    axs[3].format(title="Compat Orient")

    svg = fig.to_svg()
    assert svg.startswith("<svg")
    assert "Baseline" in svg
    assert "High Dose" in svg
    assert "Dict (Horiz)" in svg
    assert "List (Vert)" in svg

    pdf = fig.to_pdf()
    assert pdf.startswith(b"%PDF-")

    typst = fig.to_typst()
    assert "#set page(" in typst

    png = fig.to_png(dpi=100)
    assert png[:8] == b"\x89PNG\r\n\x1a\n"
    uplt.close(fig)


def test_raincloud_dataframe_and_validation() -> None:
    pd = pytest.importorskip("pandas")
    df = pd.DataFrame(_sample_groups(19))

    fig, ax = uplt.subplots()
    ax.raincloud(df, show_means=True)
    svg = fig.to_svg()
    assert "Baseline" in svg and "Low Dose" in svg and "High Dose" in svg

    with pytest.raises(ValueError, match="positions length"):
        ax.raincloud(df, positions=[0.0, 1.0])
    with pytest.raises(ValueError, match="labels length"):
        ax.raincloud(df, labels=["OnlyOne"])
    uplt.close(fig)


def test_ridgeline_joyplot_alias_medians_and_colormaps() -> None:
    groups_dict = _sample_groups(23)
    groups_list = list(groups_dict.values())
    groups_2d = np.column_stack(groups_list)

    fig, axs = uplt.subplots(ncols=3, share=False, figsize=(12.0, 4.0))
    r0 = axs[0].ridgeline(
        groups_dict,
        overlap=1.5,
        show_medians=True,
        cmap="Viridis",
    )
    axs[0].format(title="Ridgeline Viridis", xlabel="Score")

    r1 = axs[1].joyplot(
        groups_list,
        labels=["Q1", "Q2", "Q3"],
        overlap=1.8,
        bandwidth=0.5,
        show_medians=True,
    )
    axs[1].format(title="Joyplot Alias", xlabel="Score")

    r2 = axs[2].ridgeline(
        groups_2d,
        labels=["S0", "S1", "S2"],
        overlap=1.2,
        normalize_each=False,
        colors=["#e63946", "#2a9d8f", "#457b9d"],
    )
    axs[2].format(title="Global Norm")

    assert len(r0) == 3 and len(r1) == 3 and len(r2) == 3
    assert uplt.Axes.joyplot is uplt.Axes.ridgeline

    svg = fig.to_svg()
    assert svg.startswith("<svg")
    assert "Ridgeline Viridis" in svg
    assert "Joyplot Alias" in svg
    assert "Baseline" in svg
    assert "Q3" in svg

    pdf = fig.to_pdf()
    assert pdf.startswith(b"%PDF-")

    html = fig.to_html()
    assert html.startswith("<!doctype html>")
    uplt.close(fig)


def test_ridgeline_dataframe_and_error_validation() -> None:
    pd = pytest.importorskip("pandas")
    df = pd.DataFrame(_sample_groups(31))

    fig, ax = uplt.subplots()
    artists = ax.ridgeline(df, overlap=1.6, cmap="Plasma", show_medians=True)
    assert len(artists) == 3
    svg = fig.to_svg()
    assert "Baseline" in svg and "High Dose" in svg

    with pytest.raises(ValueError, match="No valid distributions"):
        ax.ridgeline([[], []])
    with pytest.raises(ValueError, match="Number of labels"):
        ax.ridgeline(df, labels=["A", "B"])
    with pytest.raises(ValueError, match="Number of positions"):
        ax.ridgeline(df, positions=[0.0, 1.0])
    uplt.close(fig)
