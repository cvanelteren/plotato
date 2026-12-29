"""Wave 2 behavioral coverage for stereonet, skewt, tie_line, clustermap, 3D voxels/contour3d, and bed."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import pandas as pd
import pytest

import plotato as plt
from plotato._extra_bio_geo_bed import _extract_geo_rings, bed
from plotato._plot3d_voxels import contour3d, voxels
from plotato.bio import clustermap
from plotato.chem._phase_mol_tie_line import tie_line
from plotato.sci_proj._stereonet_planes import _extract_directions_3d, stereonet_planes
from plotato.sci_proj.skewt import _bolton_lcl, _surface_lcl, skewt_sounding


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


def test_stereonet_skewt_and_chem_tie_line() -> None:
    # Stereonet planes & poles from DataFrame columns and 3D direction vectors
    fig_st, ax_st = plt.subplots(figsize=(3.4, 3.4))
    df_st = pd.DataFrame({"strike": [30.0, 120.0, 210.0], "dip": [45.0, 60.0, 30.0]})
    stereonet_planes(
        ax_st, "strike", "dip", data=df_st, color="#2563eb", show_poles=True
    )
    # 2-column (N, 2) array + 3D direction vectors extraction
    stereonet_planes(
        ax_st, np.array([[45.0, 30.0], [135.0, 60.0]]), color="#16a34a", show_poles=True
    )
    dirs = np.array([[0.5, 0.5, -0.707], [-0.4, 0.6, -0.693]])
    dirs_norm = _extract_directions_3d(dirs)
    assert dirs_norm is not None and dirs_norm.shape == (2, 3)
    assert "<path" in fig_st.to_svg()

    # Skew-T Bolton LCL, surface LCL, and full sounding with parcel + CAPE/CIN + LCL marker
    lcl_p, lcl_t = _bolton_lcl(1000.0, 28.0, 20.0)
    assert lcl_p is not None and 700.0 < lcl_p < 1000.0 and lcl_t < 28.0
    assert _bolton_lcl(-10.0, 20.0, 15.0) is None

    p_arr = np.array([1000.0, 925.0, 850.0, 700.0, 500.0, 300.0, 200.0])
    t_arr = np.array([28.0, 22.0, 16.0, 5.0, -14.0, -40.0, -56.0])
    td_arr = np.array([22.0, 18.0, 12.0, -2.0, -24.0, -52.0, -68.0])
    slcl = _surface_lcl(p_arr, t_arr, td_arr)
    assert slcl is not None and _surface_lcl(p_arr, t_arr, None) is None

    fig_sk, ax_sk = plt.subplots(figsize=(3.6, 3.8))
    summary = skewt_sounding(
        ax_sk,
        p_arr,
        t_arr,
        td_arr,
        parcel=True,
        shade_cape=True,
        shade_cin=True,
        lcl_marker=True,
    )
    assert summary is not None and "<path" in fig_sk.to_svg()

    # Chem binary & ternary tie_line with lever-rule labels & brackets
    fig_tl, axs_tl = plt.subplots(ncols=2, figsize=(7.0, 3.2))
    axs_tl[0].plot([0.0, 1.0], [300.0, 900.0], color="#64748b")
    res_bin = tie_line(
        axs_tl[0],
        (0.2, 600.0),
        (0.8, 600.0),
        x0=0.45,
        lever_labels=True,
        show_brackets=True,
        drop_y=300.0,
    )
    assert res_bin is not None
    res_ter = tie_line(
        axs_tl[1],
        (0.7, 0.2, 0.1),
        (0.1, 0.3, 0.6),
        x0=(0.4, 0.25, 0.35),
        ternary=True,
        lever_labels=True,
    )
    assert res_ter is not None and "<path" in fig_tl.to_svg()


def test_bio_clustermap_3d_voxels_contour3d_and_bed_rings() -> None:
    rng = np.random.default_rng(42)
    df_cm = pd.DataFrame(
        rng.normal(size=(6, 5)),
        index=[f"Gene{i}" for i in range(6)],
        columns=[f"S{j}" for j in range(5)],
    )
    cm_res = clustermap(
        df_cm,
        row_colors=["#2563eb", "#2563eb", "#dc2626", "#dc2626", "#16a34a", "#16a34a"],
        col_colors=["#f59e0b", "#f59e0b", "#7c3aed", "#7c3aed", "#0891b2"],
        z_score=0,
        figsize=(4.5, 4.2),
    )
    assert "Gene0" in cm_res.fig.to_svg() and "S0" in cm_res.fig.to_svg()

    # 3D contour3d (zdir='z' & 'x' with offset) and voxels
    fig3, axs3 = plt.subplots(ncols=2, proj="3d", figsize=(7.0, 3.2))
    gx, gy = np.meshgrid(np.linspace(-2.0, 2.0, 12), np.linspace(-2.0, 2.0, 12))
    gz = np.exp(-(gx**2 + gy**2))
    m_c3 = contour3d(
        axs3[0], gx, gy, gz, levels=6, cmap="viridis", zdir="z", offset=-0.2
    )
    assert m_c3 is not None
    contour3d(axs3[0], gx, gy, gz, levels=4, cmap="plasma", zdir="x", offset=-2.0)

    vox = np.zeros((3, 3, 3), dtype=bool)
    vox[0, 0, 0] = True
    vox[1, 1, 1] = True
    vox[2, 0, 1] = True
    fc = np.empty((3, 3, 3), dtype=object)
    fc[:] = "#2563eb"
    fc[1, 1, 1] = "#dc2626"
    voxels(axs3[1], vox, facecolors=fc, alpha=0.85)
    svg3 = fig3.to_svg()
    assert (
        svg3.count("<line") >= 20
        or svg3.count("<polyline") >= 5
        or svg3.count("<polygon") >= 5
    )

    # BED genomic intervals + GeoJSON ring extraction across Polygon, MultiPolygon, Feature, FeatureCollection
    fig_bed, ax_bed = plt.subplots(figsize=(4.5, 2.6))
    bed_recs = [
        ("chr1", 100, 350, "Peak1", 0.9, "+"),
        {"chrom": "chr1", "start": 450, "end": 720, "name": "Peak2", "strand": "-"},
        ("chr2", 200, 500, "Peak3"),
    ]
    bed(ax_bed, bed_recs, show_labels=True)
    assert "Peak1" in fig_bed.to_svg()

    poly = {
        "type": "Polygon",
        "coordinates": [[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 0.0]]],
    }
    mpoly = {
        "type": "MultiPolygon",
        "coordinates": [[[[2.0, 2.0], [3.0, 2.0], [3.0, 3.0], [2.0, 2.0]]]],
    }
    feat = {"type": "Feature", "geometry": poly, "properties": {}}
    fcoll = {
        "type": "FeatureCollection",
        "features": [feat, {"type": "Feature", "geometry": mpoly, "properties": {}}],
    }
    gcoll = {"type": "GeometryCollection", "geometries": [poly, mpoly]}

    class _GeoObj:
        __geo_interface__ = poly

    assert len(_extract_geo_rings(poly)) == 1
    assert len(_extract_geo_rings(mpoly)) == 1
    assert len(_extract_geo_rings(feat)) == 1
    assert len(_extract_geo_rings(_GeoObj())) == 1
    assert _extract_geo_rings(gcoll) == []
    assert _extract_geo_rings(fcoll) == []
