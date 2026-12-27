"""Tests for curved map graticules and collision-free edge labels (lonlabels / latlabels)."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import plotato as plt
import pytest


def _geo_labels_from_layout(fig: plt.Figure, axes_idx: int = 0) -> list[dict]:
    layout = json.loads(fig._handle.layout_json())
    return list(layout["axes"][axes_idx].get("geo_labels") or [])


def _assert_zero_bbox_overlap(labels: list[dict], context: str = "") -> None:
    for i in range(len(labels)):
        a = labels[i]["bbox"]
        for j in range(i + 1, len(labels)):
            b = labels[j]["bbox"]
            overlaps = a[0] < b[2] and a[2] > b[0] and a[1] < b[3] and a[3] > b[1]
            assert not overlaps, (
                f"Overlapping geo edge labels in {context}: "
                f"{labels[i]['text']} ({a}) vs {labels[j]['text']} ({b})"
            )


@pytest.mark.parametrize(
    "proj_name,kwargs",
    [
        ("robinson", {"lonlines": 30, "latlines": 30}),
        ("mollweide", {"lonlines": 60, "latlines": 30}),
        ("equal_earth", {"lonlines": 30, "latlines": 30}),
        (
            "lcc",
            {
                "lonlim": (-125, -65),
                "latlim": (24, 50),
                "lonlines": 15,
                "latlines": 10,
            },
        ),
        ("npstere", {"boundinglat": 60, "lonlines": 30}),
        ("spstere", {"boundinglat": -60, "lonlines": 30}),
        ("ortho", {"lonlines": 30, "latlines": 30}),
        ("platecarree", {"lonlines": 60, "latlines": 30}),
        ("mercator", {"lonlines": 60, "latlines": 30}),
    ],
)
def test_curved_graticule_labels_all_projections_and_backends(
    proj_name: str, kwargs: dict
) -> None:
    proj = (
        plt.Proj("ortho", center_lon=-30.0, center_lat=35.0)
        if proj_name == "ortho"
        else plt.Proj(proj_name)
    )
    fig, ax = plt.subplots(proj=proj, figsize=(5.2, 3.6))
    ax.format(
        coast=True,
        lonlabels="bt" if proj_name not in ("npstere", "spstere") else True,
        latlabels="lr" if proj_name not in ("npstere", "spstere") else False,
        **kwargs,
    )

    labels = _geo_labels_from_layout(fig)
    assert len(labels) > 0, f"expected edge labels for {proj_name}"
    _assert_zero_bbox_overlap(labels, context=proj_name)

    # Full backend parity: SVG, PDF, CPU PNG, and default (WGPU/CPU) PNG
    svg = fig.to_svg()
    assert "<svg" in svg and "</svg>" in svg
    for lbl in labels:
        assert lbl["text"] in svg, f"SVG missing label {lbl['text']} for {proj_name}"

    pdf = fig.to_pdf()
    assert pdf.startswith(b"%PDF-") and len(pdf) > 600

    png_cpu = fig.to_png(backend="cpu")
    assert png_cpu.startswith(b"\x89PNG\r\n\x1a\n") and len(png_cpu) > 600

    png_def = fig.to_png()
    assert png_def.startswith(b"\x89PNG\r\n\x1a\n") and len(png_def) > 600


@pytest.mark.parametrize(
    "lonlabels,latlabels,expected_lon_sides,expected_lat_sides",
    [
        ("b", False, {0}, set()),
        ("t", False, {1}, set()),
        ("bt", False, {0, 1}, set()),
        (False, "l", set(), {2}),
        (False, "r", set(), {3}),
        (False, "lr", set(), {2, 3}),
        ("bt", "lr", {0, 1}, {2, 3}),
        (True, True, {0}, {2}),
        (False, False, set(), set()),
    ],
)
def test_ultraplot_side_flags(
    lonlabels: object,
    latlabels: object,
    expected_lon_sides: set[int],
    expected_lat_sides: set[int],
) -> None:
    fig, ax = plt.subplots(proj="robinson", figsize=(5.5, 3.4))
    ax.format(
        coast=True,
        lonlines=60,
        latlines=30,
        lonlabels=lonlabels,
        latlabels=latlabels,
    )
    labels = _geo_labels_from_layout(fig)
    _assert_zero_bbox_overlap(labels, context=f"lon={lonlabels},lat={latlabels}")

    lon_sides = {int(l["side"]) for l in labels if l["is_lon"]}
    lat_sides = {int(l["side"]) for l in labels if not l["is_lon"]}
    assert lon_sides == expected_lon_sides
    assert lat_sides == expected_lat_sides


def test_rotate_labels_tangent_aligned_on_curved_lcc_and_polar() -> None:
    # Lambert Conformal Conic curved wedge
    fig_flat, ax_flat = plt.subplots(proj="lcc", figsize=(5.5, 3.8))
    ax_flat.format(
        coast=True,
        lonlim=(-125, -65),
        latlim=(24, 50),
        lonlines=15,
        latlines=10,
        lonlabels="bt",
        latlabels="lr",
        rotate_labels=False,
    )
    flat_labels = _geo_labels_from_layout(fig_flat)
    assert all(abs(float(l["rotation_deg"])) < 1e-6 for l in flat_labels)
    _assert_zero_bbox_overlap(flat_labels, context="lcc_flat")

    fig_rot, ax_rot = plt.subplots(proj="lcc", figsize=(5.5, 3.8))
    ax_rot.format(
        coast=True,
        lonlim=(-125, -65),
        latlim=(24, 50),
        lonlines=15,
        latlines=10,
        lonlabels="bt",
        latlabels="lr",
        rotate_labels=True,
    )
    rot_labels = _geo_labels_from_layout(fig_rot)
    _assert_zero_bbox_overlap(rot_labels, context="lcc_rotated")
    assert any(abs(float(l["rotation_deg"])) > 5.0 for l in rot_labels)
    assert all(-90.0 <= float(l["rotation_deg"]) <= 90.0 for l in rot_labels)
    svg_rot = fig_rot.to_svg()
    assert 'transform="rotate(' in svg_rot


def test_zero_overlap_under_dense_poles_and_tight_zoom() -> None:
    # Tight regional zoom with fine 1-degree ticks and DMS labels
    fig_zoom, ax_zoom = plt.subplots(proj="lcc", figsize=(4.2, 3.0))
    ax_zoom.format(
        coast=True,
        lonlim=(-100.0, -92.0),
        latlim=(36.0, 42.0),
        lonlines=1.0,
        latlines=1.0,
        lonlabels="bt",
        latlabels="lr",
        dms=True,
    )
    zoom_labels = _geo_labels_from_layout(fig_zoom)
    assert len(zoom_labels) > 0
    _assert_zero_bbox_overlap(zoom_labels, context="tight_zoom_dms")

    # Dense polar circle where converging meridians would collide without thinning
    fig_pol, ax_pol = plt.subplots(proj="npstere", figsize=(3.6, 3.6))
    ax_pol.format(
        coast=True,
        boundinglat=65.0,
        lonlines=10.0,
        lonlabels=True,
    )
    pol_labels = _geo_labels_from_layout(fig_pol)
    _assert_zero_bbox_overlap(pol_labels, context="dense_polar")
    texts = {l["text"] for l in pol_labels}
    for cardinal in ("0°", "90°E", "90°W", "180°"):
        assert cardinal in texts, f"cardinal {cardinal} missing after polar thinning"


def test_dms_formatting_explicit_lines_and_minor_graticules() -> None:
    fig, ax = plt.subplots(proj="robinson", figsize=(6.0, 3.6))
    ax.format(
        coast=True,
        lonlines=[-120.5, 0.0, 120.5],
        latlines=[-66.5, -23.5, 0.0, 23.5, 66.5],
        lonlabels="b",
        latlabels="lr",
        dms=True,
        geogridminor=True,
    )
    labels = _geo_labels_from_layout(fig)
    _assert_zero_bbox_overlap(labels, context="explicit_dms")
    texts = {l["text"] for l in labels}
    assert "23°30'N" in texts
    assert "66°30'S" in texts
    assert "120°30'W" in texts
    assert "0°" in texts

    svg_minor = fig.to_svg()
    assert 'stroke-opacity="0.14"' in svg_minor

    # Turning minor graticules off removes minor stroke layer
    fig_nom, ax_nom = plt.subplots(proj="robinson", figsize=(6.0, 3.6))
    ax_nom.format(
        coast=True,
        lonlines=[-120.5, 0.0, 120.5],
        latlines=[-66.5, -23.5, 0.0, 23.5, 66.5],
        lonlabels="b",
        latlabels="lr",
        dms=True,
        geogridminor=False,
    )
    svg_no_minor = fig_nom.to_svg()
    assert 'stroke-opacity="0.14"' not in svg_no_minor
    assert len(svg_minor) > len(svg_no_minor)


def test_save_png_and_pdf_renders_to_temp_dir() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        out_dir = Path(tmpdir)
        fig, axs = plt.subplots(
            ncols=2,
            nrows=2,
            proj=("robin", "lcc", "npstere", "ortho"),
            figsize=(8.5, 6.2),
        )
        axs[0].format(
            coast=True,
            lonlabels="bt",
            latlabels="lr",
            lonlines=60,
            latlines=30,
            title="Robinson",
        )
        axs[1].format(
            coast=True,
            lonlim=(-125, -65),
            latlim=(24, 50),
            lonlines=15,
            latlines=10,
            lonlabels="bt",
            latlabels="lr",
            rotate_labels=True,
            title="LCC Rotated",
        )
        axs[2].format(
            coast=True,
            boundinglat=60,
            lonlines=30,
            lonlabels=True,
            title="North Polar Stereo",
        )
        axs[3].format(
            coast=True,
            lonlabels="bt",
            latlabels="lr",
            lonlines=30,
            latlines=30,
            title="Orthographic",
        )

        for idx in range(4):
            _assert_zero_bbox_overlap(
                _geo_labels_from_layout(fig, idx), context=f"panel_{idx}"
            )

        png_path = out_dir / "curved_graticules.png"
        pdf_path = out_dir / "curved_graticules.pdf"
        fig.save(png_path, dpi=120)
        fig.save(pdf_path)
        assert png_path.exists() and png_path.stat().st_size > 2000
        assert pdf_path.exists() and pdf_path.stat().st_size > 2000
