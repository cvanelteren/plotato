"""Tests for native Rust-backed circular & multidimensional plots (chord, parallel_coords, radar/spider)."""

from __future__ import annotations

import numpy as np
import pytest

import plotato as mp


def _assert_valid_svg(svg: str) -> None:
    assert isinstance(svg, str)
    assert svg.lstrip().startswith("<svg")
    assert "</svg>" in svg


def test_chord_and_chord_diagram_symmetric_and_directed() -> None:
    sym_mat = np.array(
        [
            [2.0, 5.0, 3.0],
            [5.0, 0.0, 4.0],
            [3.0, 4.0, 0.0],
        ]
    )
    dir_mat = np.array(
        [
            [0.0, 6.0, 2.0],
            [1.0, 0.0, 5.0],
            [4.0, 0.0, 1.0],
        ]
    )

    fig, axs = mp.subplots(1, 2, share=False)
    axs[0].chord(
        sym_mat,
        labels=["North", "East", "West"],
        gap_deg=1.8,
        alpha=0.55,
    )
    axs[0].format(title="Symmetric Chord")

    axs[1].chord_diagram(
        dir_mat,
        labels=["Alpha", "Beta", "Gamma"],
        rotate_labels=True,
        colors=["#2b5b84", "#d97706", "#059669"],
    )
    axs[1].format(title="Directed Chord")

    svg = fig.to_svg()
    _assert_valid_svg(svg)
    for token in ("North", "East", "West", "Alpha", "Beta", "Gamma"):
        assert token in svg

    pdf = fig.to_pdf()
    assert pdf.startswith(b"%PDF-")

    with pytest.raises(ValueError):
        fig_err, ax_err = mp.subplots()
        ax_err.chord(np.ones((2, 3)))


def test_parallel_coords_normalized_curved_and_unnormalized() -> None:
    rows = np.array(
        [
            [5.1, 3.5, 1.4, 0.2],
            [4.9, 3.0, 1.4, 0.2],
            [7.0, 3.2, 4.7, 1.4],
            [6.4, 3.2, 4.5, 1.5],
            [6.3, 3.3, 6.0, 2.5],
            [5.8, 2.7, 5.1, 1.9],
        ]
    )
    cols = ["Sepal L", "Sepal W", "Petal L", "Petal W"]
    species = ["Setosa", "Setosa", "Versicolor", "Versicolor", "Virginica", "Virginica"]

    fig, axs = mp.subplots(1, 3, share=False)

    # 1. Normalized straight polylines with string groups + legend
    axs[0].parallel_coords(
        rows,
        columns=cols,
        groups=species,
        normalize=True,
        curved=False,
        legend="ur",
    )
    axs[0].format(title="Normalized")

    # 2. Smooth Catmull-Rom curves with explicit group_ids + group_labels
    axs[1].parallel_coordinates(
        rows,
        columns=cols,
        group_ids=[0, 0, 1, 1, 2, 2],
        group_labels=["Setosa", "Versicolor", "Virginica"],
        normalize=True,
        curved=True,
        curve_steps=14,
        legend=True,
    )
    axs[1].format(title="Curved")

    # 3. Dict input + shared unnormalized scale
    data_dict = {
        "M1": [10.0, 14.0, 22.0, 26.0],
        "M2": [12.0, 18.0, 19.0, 28.0],
        "M3": [15.0, 16.0, 24.0, 31.0],
    }
    axs[2].parallel_coords(
        data_dict,
        groups=["Ctrl", "Ctrl", "Treated", "Treated"],
        normalize=False,
        curved=False,
    )
    axs[2].format(title="Shared Scale")

    svg = fig.to_svg()
    _assert_valid_svg(svg)
    for token in ("Sepal L", "Petal W", "Setosa", "Virginica", "M1", "M3"):
        assert token in svg

    pdf = fig.to_pdf()
    assert pdf.startswith(b"%PDF-")

    with pytest.raises(ValueError):
        _, ax_bad = mp.subplots()
        ax_bad.parallel_coords(np.ones((4, 1)), columns=["OnlyOne"])


def test_radar_and_spider_polygonal_circular_and_dict_inputs() -> None:
    labels = ["Acc", "Speed", "Mem", "Robust", "Scale"]
    models = {
        "Model A": [0.90, 0.72, 0.85, 0.65, 0.80],
        "Model B": [0.62, 0.94, 0.70, 0.92, 0.74],
    }

    fig, axs = mp.subplots(1, 3, share=False)

    # 1. Polygonal radar via dict input + legend
    axs[0].radar(models, labels=labels, n_rings=4, circular=False, legend="ur")
    axs[0].format(title="Polygonal Radar")

    # 2. Circular spider alias via 2D array + bg_color + r_lim
    axs[1].spider(
        np.array([[80.0, 65.0, 90.0, 75.0, 88.0], [60.0, 92.0, 70.0, 84.0, 66.0]]),
        labels=labels,
        series_labels=["Baseline", "Candidate"],
        n_rings=5,
        circular=True,
        r_lim=(0.0, 100.0),
        bg_color="#f4f6f9",
        fill_alpha=0.22,
        legend=True,
    )
    axs[1].format(title="Circular Spider")

    # 3. Single 1D series outline-only via radar_chart alias
    axs[2].radar_chart(
        [0.85, 0.70, 0.90, 0.60],
        labels=["A", "B", "C", "D"],
        fill=False,
        colors=["#2b5b84"],
    )
    axs[2].format(title="Outline Only")

    svg = fig.to_svg()
    _assert_valid_svg(svg)
    for token in ("Acc", "Speed", "Model A", "Model B", "Baseline", "Candidate"):
        assert token in svg

    pdf = fig.to_pdf()
    assert pdf.startswith(b"%PDF-")

    html = fig.to_html()
    assert html.lstrip().startswith("<!doctype html>")

    with pytest.raises(ValueError):
        _, ax_bad = mp.subplots()
        ax_bad.radar([0.5, 0.8], labels=["X", "Y"])
