"""Wave 2 behavioral coverage tests for phylogeny, PSD/eventplot/spectra, beeswarm/ridgeline, and sankey/treemap."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import pytest

import plotato as plt
from plotato._extra_flow_sankey import sankey
from plotato._extra_flow_treemap import treemap
from plotato._extra_network_phylogeny import (
    _parse_dict_tree,
    _parse_linkage_tree,
    _parse_newick,
    phylogeny,
)
from plotato._extra_primitives_eventplot import eventplot
from plotato._extra_primitives_psd import cohere, csd, psd, specgram
from plotato._extra_primitives_spectra import (
    acorr,
    angle_spectrum,
    magnitude_spectrum,
    phase_spectrum,
    xcorr,
)
from plotato._extra_stats_beeswarm import beeswarm
from plotato._extra_stats_ridgeline import ridgeline


@pytest.fixture(autouse=True)
def _restore_current_figure() -> Iterator[None]:
    """Restore Plotato's active current-figure pointer around every Wave 2 test."""
    import importlib

    fig_mod = importlib.import_module("plotato.figure")
    prev = fig_mod._CURRENT_FIGURE
    try:
        yield
    finally:
        fig_mod._CURRENT_FIGURE = prev


def test_phylogeny_newick_dict_linkage_rectangular_and_circular() -> None:
    nwk = "(('Homo sapiens':0.1,Chimp:0.12):0.2,(Mouse:0.3,Rat:0.25):0.15);"
    root = _parse_newick(nwk)
    assert len(root.children) == 2
    with pytest.raises(ValueError, match="Empty Newick"):
        _parse_newick("   ")
    with pytest.raises(ValueError, match="Malformed Newick"):
        _parse_newick("(A,B")

    d_root = _parse_dict_tree({"Clade1": {"A": 0.2, "B": 0.3}, "C": 0.5})
    assert len(d_root.children) == 2
    z_link = np.array([[0.0, 1.0, 0.4, 2.0], [2.0, 3.0, 0.9, 3.0]])
    l_root = _parse_linkage_tree(z_link)
    assert len(l_root.children) == 2
    with pytest.raises(ValueError, match="Linkage matrix"):
        _parse_linkage_tree(np.zeros((2, 3)))

    # All 4 rectangular orientations + circular layout with node markers + ladderize + reverse
    fig, axs = plt.subplots(nrows=2, ncols=3, refwidth=2.4)
    phylogeny(axs[0, 0], nwk, orientation="right", ladderize=True, node_size=16.0)
    phylogeny(
        axs[0, 1], {"Root": {"X": 0.2, "Y": 0.5}}, orientation="left", reverse=True
    )
    phylogeny(axs[0, 2], z_link, orientation="up", node_size=12.0)
    phylogeny(axs[1, 0], nwk, orientation="down")
    phylogeny(
        axs[1, 1],
        nwk,
        circular=True,
        start=0.0,
        end=330.0,
        align_leaf_label=True,
        node_size=14.0,
    )
    phylogeny(axs[1, 2], nwk, polar=True, align_leaf_label=False, show_labels=False)
    with pytest.raises(ValueError, match="Unknown orientation"):
        phylogeny(axs[0, 0], nwk, orientation="sideways")

    svg = fig.to_svg()
    assert "Homo sapiens" in svg and "Mouse" in svg


def test_extra_primitives_psd_spectra_and_eventplot() -> None:
    rng = np.random.default_rng(21)
    fs = 100.0
    t = np.arange(256) / fs
    sig1 = np.sin(2.0 * np.pi * 10.0 * t) + 0.2 * rng.normal(size=t.size)
    sig2 = np.sin(2.0 * np.pi * 10.0 * t + 0.4) + 0.2 * rng.normal(size=t.size)

    fig, axs = plt.subplots(nrows=2, ncols=3, refwidth=2.4)
    assert (
        psd(
            axs[0, 0],
            sig1,
            NFFT=64,
            Fs=fs,
            noverlap=32,
            scale_by_freq=True,
            color="#2563eb",
        )
        is not None
    )
    assert (
        magnitude_spectrum(axs[0, 1], sig1, Fs=fs, scale="dB", color="#16a34a")
        is not None
    )
    assert phase_spectrum(axs[0, 2], sig1, Fs=fs, color="#dc2626") is not None
    assert angle_spectrum(axs[1, 0], sig1, Fs=fs, color="#7c3aed") is not None
    assert (
        cohere(axs[1, 1], sig1, sig2, NFFT=64, Fs=fs, noverlap=32, color="#0284c7")
        is not None
    )
    assert (
        csd(axs[1, 2], sig1, sig2, NFFT=64, Fs=fs, noverlap=32, color="#d97706")
        is not None
    )

    # specgram, acorr, xcorr
    fig_sp, axs_sp = plt.subplots(ncols=3, refwidth=2.4)
    m_sg = specgram(axs_sp[0], sig1, NFFT=64, Fs=fs, noverlap=32)
    assert m_sg is not None
    assert acorr(axs_sp[1], sig1[:64], maxlags=10) is not None
    assert xcorr(axs_sp[2], sig1[:64], sig2[:64], maxlags=10) is not None
    assert "<image" in fig_sp.to_svg() or "<path" in fig_sp.to_svg()

    # Eventplot: horizontal & vertical, sequence of arrays, custom offsets/linelengths/colors/linestyles
    fig_ev, axs_ev = plt.subplots(ncols=2, refwidth=2.8)
    spikes = [rng.uniform(0.0, 10.0, 12), rng.uniform(0.0, 10.0, 8), np.array([])]
    eventplot(
        axs_ev[0],
        spikes,
        orientation="horizontal",
        lineoffsets=[0.0, 2.0, 4.0],
        linelengths=[0.8, 0.6, 0.5],
        linewidths=[1.2, 1.5, 1.0],
        colors=["#2563eb", "#dc2626", "#16a34a"],
        linestyles=["-", "--", ":"],
    )
    eventplot(axs_ev[1], spikes[0], orientation="vertical", color="#0f766e")

    assert "<path" in fig.to_svg() or "<polyline" in fig.to_svg()
    assert "#2563eb" in fig_ev.to_svg().lower()


def test_extra_stats_beeswarm_ridgeline_and_flow_sankey_treemap() -> None:
    rng = np.random.default_rng(33)
    groups = [
        rng.normal(0.0, 1.0, 24),
        rng.normal(1.5, 0.8, 24),
        rng.normal(-0.8, 1.2, 24),
    ]

    fig, axs = plt.subplots(nrows=2, ncols=2, refwidth=2.8)
    # Beeswarm vertical with dict input, custom styles, and zero line
    beeswarm(
        axs[0, 0],
        {"Ctrl": groups[0], "Low": groups[1], "High": groups[2]},
        color=["#2563eb", "#16a34a", "#dc2626"],
        s=18.0,
        width=0.65,
        zero_line=True,
    )
    # Ridgeline with fill, palette, overlap, labels
    ridgeline(
        axs[0, 1],
        {"G1": groups[0], "G2": groups[1], "G3": groups[2]},
        overlap=0.5,
        colors=["#2563eb", "#0f766e", "#9333ea"],
        alpha=0.7,
    )
    # Sankey flow diagram
    sankey(
        axs[1, 0],
        flows=[
            ("Solar", "Grid", 40.0),
            ("Wind", "Grid", 35.0),
            ("Grid", "Homes", 45.0),
            ("Grid", "Industry", 30.0),
        ],
        colors=["#f59e0b", "#0284c7", "#475569", "#16a34a", "#dc2626"],
        show_values=True,
    )
    # Treemap with values, labels, colors, values formatting
    treemap(
        axs[1, 1],
        values=[42.0, 28.0, 16.0, 9.0, 5.0],
        labels=["Compute", "Storage", "Network", "Memory", "Other"],
        colors=["#2563eb", "#0f766e", "#f59e0b", "#dc2626", "#7c3aed"],
        show_values=True,
    )

    svg = fig.to_svg()
    assert "Ctrl" in svg and "Solar" in svg and "Compute" in svg
