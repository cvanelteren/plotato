"""Tests for Wulff/Schmidt stereonets, planes, poles, small circles, and cubic IPF triangles."""

from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd
import pytest

import plotato as plt
from plotato.sci_proj import (
    ipf_triangle,
    stereonet_grid,
    stereonet_planes,
    stereonet_poles,
    stereonet_small_circle,
)


def _assert_valid_svg(svg: str, *, expected_text: str | None = None) -> None:
    assert isinstance(svg, str)
    assert "<svg" in svg
    assert "</svg>" in svg
    assert len(svg) > 500
    if expected_text is not None:
        assert expected_text in svg


def _assert_valid_pdf(pdf_bytes: bytes) -> None:
    assert isinstance(pdf_bytes, (bytes, bytearray))
    assert pdf_bytes.startswith(b"%PDF-")
    assert len(pdf_bytes) > 500


def _assert_valid_png(png_bytes: bytes) -> None:
    assert isinstance(png_bytes, (bytes, bytearray))
    assert png_bytes.startswith(b"\x89PNG\r\n\x1a\n")
    assert len(png_bytes) > 500


def _expected_radius(plunge_deg: float, kind: str) -> float:
    colat_rad = math.radians(90.0 - plunge_deg)
    if kind == "wulff":
        return math.tan(0.5 * colat_rad)
    return math.sqrt(2.0) * math.sin(0.5 * colat_rad)


def test_stereonet_grid_wulff_schmidt_aliases_and_styling() -> None:
    """Grid configures equal-aspect hidden-spine axes, cardinals, azimuth ticks, and themes."""
    fig, axs = plt.subplots(1, 3, figsize=(11.4, 3.8))

    # 1. Default Schmidt grid with custom spacing and facecolor disk
    ret0 = axs[0].stereonet(
        kind="equal-area",
        grid_spacing_deg=15.0,
        major_spacing_deg=45.0,
        fc="#f8fafc",
        show_azimuth_ticks=True,
        azimuth_tick_spacing_deg=45.0,
    )
    assert ret0 is axs[0]
    assert axs[0]._stereonet_kind == "schmidt"

    # 2. Wulff grid via functional API without interior grid or cardinals
    ret1 = stereonet_grid(
        axs[1],
        kind="stereographic",
        show_grid=False,
        show_cardinals=False,
        primitive_color="#1e293b",
        primitive_linewidth=1.8,
    )
    assert ret1 is axs[1]
    assert axs[1]._stereonet_kind == "wulff"

    # 3. Dark axes background with major_spacing_deg=None and Lambert alias
    axs[2].format(facecolor="#0f172a")
    stereonet_grid(
        axs[2],
        kind="lambert",
        grid_spacing_deg=30.0,
        major_spacing_deg=None,
        n_pts=61,
    )
    assert axs[2]._stereonet_kind == "schmidt"

    spec = json.loads(fig.to_json())
    ax0, ax1, ax2 = spec["axes"]

    for ax_spec in (ax0, ax1, ax2):
        cfg = ax_spec["config"]
        assert cfg["aspect"] == pytest.approx(1.0)
        assert cfg["grid_x"] is False
        assert cfg["grid_y"] is False
        assert cfg["xticks"] == []
        assert cfg["yticks"] == []
        assert cfg["spines"] == {
            "left": False,
            "right": False,
            "top": False,
            "bottom": False,
        }

    # Background disk patch on axs[0]
    assert len(ax0["patches"]) == 1
    assert ax0["patches"][0]["Circle"]["radius"] == pytest.approx(1.0)

    # Cardinals + 45-deg azimuth ticks (45, 135, 225, 315)
    texts0 = [a["text"] for a in ax0["annotations"]]
    for cardinal in ("N", "E", "S", "W"):
        assert cardinal in texts0
    for deg_lbl in ("45\u00b0", "135\u00b0", "225\u00b0", "315\u00b0"):
        assert deg_lbl in texts0

    # show_grid=False and show_cardinals=False emits center cross (2) + primitive circle (1)
    assert ax1["annotations"] == []
    assert len(ax1["series"]) == 3

    # Interior grid lines and primitive circle stay within r <= 1; tick segments extend to r <= 1.045
    for s in ax0["series"]:
        line = s["Line"]
        r = np.hypot(np.asarray(line["x"]), np.asarray(line["y"]))
        if len(line["x"]) == 2 and line["zorder"] == 6:
            assert np.all(r <= 1.045 + 1e-9)
        else:
            assert np.all(r <= 1.0 + 1e-11)

    _assert_valid_svg(fig.to_svg(), expected_text="N")
    _assert_valid_pdf(fig.to_pdf())
    _assert_valid_png(fig.to_png(dpi=96.0, backend="cpu"))


@pytest.mark.parametrize("kind", ["wulff", "schmidt"])
def test_stereonet_planes_geometry_rhr_and_poles(kind: str) -> None:
    """Right-hand-rule planes trace lower-hemisphere great circles and optional poles."""
    fig, ax = plt.subplots(figsize=(4.8, 4.8))
    ax.stereonet(kind=kind, show_grid=False, show_cardinals=False)

    # Strike=0, Dip=30 -> dips 30 deg East; midpoint sits at (trend=90, plunge=30)
    # Strike=90, Dip=60 -> dips 60 deg South; midpoint sits at (trend=180, plunge=60)
    strikes = np.array([0.0, 90.0, math.nan])
    dips = np.array([30.0, 60.0, 45.0])

    ret = ax.stereonet_planes(
        strikes,
        dips,
        n_pts=81,
        cycle_colors=True,
        lw=1.8,
        ls="-",
        label="Bedding",
        show_poles=True,
        pole_marker="s",
        pole_markersize=40.0,
    )
    assert ret is ax

    spec = json.loads(fig.to_json())
    ax_spec = spec["axes"][0]
    # 3 grid series + 2 valid plane Line series + 2 color-matched pole Scatter series
    assert len(ax_spec["series"]) == 7

    plane_lines = [s["Line"] for s in ax_spec["series"][3:] if "Line" in s]
    assert len(plane_lines) == 2
    assert [ln["label"] for ln in plane_lines] == ["Bedding", None]
    assert plane_lines[0]["color"] != plane_lines[1]["color"]

    # Plane 0: strike=0 -> endpoints at N (0, 1) and S (0, -1), midpoint East at r_expected(30)
    ln0 = plane_lines[0]
    assert ln0["x"][0] == pytest.approx(0.0, abs=1e-11)
    assert ln0["y"][0] == pytest.approx(1.0, abs=1e-11)
    assert ln0["x"][-1] == pytest.approx(0.0, abs=1e-11)
    assert ln0["y"][-1] == pytest.approx(-1.0, abs=1e-11)
    mid0 = len(ln0["x"]) // 2
    assert ln0["x"][mid0] == pytest.approx(_expected_radius(30.0, kind), abs=1e-11)
    assert ln0["y"][mid0] == pytest.approx(0.0, abs=1e-11)

    # Plane 1: strike=90 -> endpoints at E (1, 0) and W (-1, 0), midpoint South at -r_expected(60)
    ln1 = plane_lines[1]
    assert ln1["x"][0] == pytest.approx(1.0, abs=1e-11)
    assert ln1["y"][0] == pytest.approx(0.0, abs=1e-11)
    assert ln1["x"][-1] == pytest.approx(-1.0, abs=1e-11)
    assert ln1["y"][-1] == pytest.approx(0.0, abs=1e-11)
    mid1 = len(ln1["x"]) // 2
    assert ln1["x"][mid1] == pytest.approx(0.0, abs=1e-11)
    assert ln1["y"][mid1] == pytest.approx(-_expected_radius(60.0, kind), abs=1e-11)

    # Every point lies on or inside the primitive unit circle
    for ln in plane_lines:
        r2 = np.asarray(ln["x"]) ** 2 + np.asarray(ln["y"]) ** 2
        assert np.all(r2 <= 1.0 + 1e-11)

    # Normal poles from show_poles=True (per-plane color-matched Scatter series under cycle_colors=True):
    # Plane (0, 30) -> pole (trend=270, plunge=60) along -x
    # Plane (90, 60) -> pole (trend=0, plunge=30) along +y
    pole_scatters = [s["Scatter"] for s in ax_spec["series"][3:] if "Scatter" in s]
    assert len(pole_scatters) == 2
    assert all(p["marker"] == "Square" for p in pole_scatters)
    assert pole_scatters[0]["color"] == plane_lines[0]["color"]
    assert pole_scatters[1]["color"] == plane_lines[1]["color"]
    assert [p["x"][0] for p in pole_scatters] == pytest.approx(
        [-_expected_radius(60.0, kind), 0.0], abs=1e-11
    )
    assert [p["y"][0] for p in pole_scatters] == pytest.approx(
        [0.0, _expected_radius(30.0, kind)], abs=1e-11
    )


def test_stereonet_planes_dataframe_and_table_inputs() -> None:
    """Planes accept 2-column arrays, Pandas DataFrames, and empty inputs cleanly."""
    fig, axs = plt.subplots(1, 2, figsize=(8.4, 4.0))
    axs[0].stereonet("wulff")
    axs[1].stereonet("schmidt")

    df = pd.DataFrame({"strike": [35.0, 140.0, np.nan], "dip": [40.0, 75.0, 20.0]})
    stereonet_planes(axs[0], "strike", "dip", data=df, color="#0284c7", ls="--", lw=1.6)
    # 2-column DataFrame passed directly without dips argument
    axs[1].stereonet_planes(df[["strike", "dip"]], color="#dc2626")
    # 2D (N, 2) array and empty inputs
    axs[1].stereonet_planes(np.array([[210.0, 50.0]]), ls=":")
    axs[1].stereonet_planes([], [])

    spec = json.loads(fig.to_json())
    assert spec["axes"][0]["series"][-1]["Line"]["linestyle"] == "Dashed"
    assert spec["axes"][1]["series"][-1]["Line"]["linestyle"] == "Dotted"


def test_stereonet_poles_projections_from_planes_colormap_and_labels() -> None:
    """Poles support Wulff/Schmidt exact projections, antipodal wrap, cmap, and labels."""
    fig, axs = plt.subplots(1, 2, figsize=(9.6, 4.4))
    axs[0].stereonet("wulff", show_grid=False, show_cardinals=False)
    axs[1].stereonet("schmidt", show_grid=False, show_cardinals=False)

    # Lineations: N, E, S, W, vertical, negative plunge (-30 at trend 40 -> +30 at trend 220), and NaN
    trends = [0.0, 90.0, 180.0, 270.0, 123.0, 40.0, float("inf")]
    plunges = [0.0, 0.0, 0.0, 0.0, 90.0, -30.0, 15.0]
    mappable = axs[0].stereonet_poles(
        trends,
        plunges,
        c_values=[10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0],
        cmap="viridis",
        vmin=0.0,
        vmax=70.0,
        marker="^",
        s=48.0,
        ec="#111827",
        label="Plunge metric",
        point_labels=["N", "E", "S", "W", "V", "Wrap", "Skip"],
        colorbar=True,
        colorbar_kw={"label": "Metric ($m$)"},
    )
    assert isinstance(mappable, plt.Mappable)
    assert mappable.vmin == pytest.approx(0.0)
    assert mappable.vmax == pytest.approx(70.0)

    # Schmidt pole radii strictly exceed Wulff radii for intermediate plunges (0 < plunge < 90)
    r_wulff_30 = _expected_radius(30.0, "wulff")
    r_schmidt_30 = _expected_radius(30.0, "schmidt")
    assert r_schmidt_30 > r_wulff_30

    # Plane normal poles via from_planes=True + data= DataFrame + single color string via c=
    plane_df = pd.DataFrame({"strike": [0.0, 90.0, 180.0], "dip": [30.0, 45.0, 60.0]})
    ret = stereonet_poles(
        axs[1],
        "strike",
        "dip",
        from_planes=True,
        data=plane_df,
        c="#e11d48",
        point_labels=["P1", "P2", "P3"],
        label="Fault poles",
    )
    assert ret is axs[1]
    # Empty poles are a clean no-op
    axs[1].stereonet_poles([], [])

    spec = json.loads(fig.to_json())
    ax0 = spec["axes"][0]
    scatter0 = next(s["Scatter"] for s in ax0["series"] if "Scatter" in s)
    assert scatter0["marker"] == "TriangleUp"
    assert len(scatter0["x"]) == 6
    assert scatter0["c_values"] == pytest.approx([10.0, 20.0, 30.0, 40.0, 50.0, 60.0])

    # Verify N, E, S, W, vertical, and antipodally wrapped coordinates
    wrap_az = math.radians(220.0)
    expected_x0 = [0.0, 1.0, 0.0, -1.0, 0.0, r_wulff_30 * math.sin(wrap_az)]
    expected_y0 = [1.0, 0.0, -1.0, 0.0, 0.0, r_wulff_30 * math.cos(wrap_az)]
    np.testing.assert_allclose(scatter0["x"], expected_x0, atol=1e-11)
    np.testing.assert_allclose(scatter0["y"], expected_y0, atol=1e-11)

    ann_texts0 = [a["text"] for a in ax0["annotations"]]
    assert ann_texts0 == ["N", "E", "S", "W", "V", "Wrap"]

    # Plane poles on axs[1] in Schmidt projection:
    # (0, 30) -> (270, 60), (90, 45) -> (0, 45), (180, 60) -> (90, 30)
    ax1 = spec["axes"][1]
    scatter1 = next(s["Scatter"] for s in ax1["series"] if "Scatter" in s)
    np.testing.assert_allclose(
        scatter1["x"],
        [-_expected_radius(60.0, "schmidt"), 0.0, _expected_radius(30.0, "schmidt")],
        atol=1e-11,
    )
    np.testing.assert_allclose(
        scatter1["y"],
        [0.0, _expected_radius(45.0, "schmidt"), 0.0],
        atol=1e-11,
    )
    assert [a["text"] for a in ax1["annotations"]] == ["P1", "P2", "P3"]

    _assert_valid_svg(fig.to_svg(), expected_text="Wrap")
    _assert_valid_pdf(fig.to_pdf())
    _assert_valid_png(fig.to_png(dpi=96.0, backend="cpu"))


def test_stereonet_small_circle_interior_splitting_and_wulff_circularity() -> None:
    """Small circles handle interior, equator-crossing split, 90-deg great circle, and Wulff circularity."""
    fig, axs = plt.subplots(1, 2, figsize=(9.2, 4.4))
    axs[0].stereonet("wulff", show_grid=False, show_cardinals=False)
    axs[1].stereonet("schmidt", show_grid=False, show_cardinals=False)

    # 1. Fully interior Wulff small circle -> 1 closed segment forming a Euclidean circle
    ret = axs[0].stereonet_small_circle(
        60.0,
        60.0,
        20.0,
        n_pts=73,
        color="#2563eb",
        ls="-",
        lw=1.7,
        label="Interior cone",
    )
    assert ret is axs[0]

    # 2. Equator-crossing small circle in Schmidt -> 2 open segments meeting unit circle
    stereonet_small_circle(
        axs[1],
        45.0,
        15.0,
        35.0,
        n_pts=90,
        color="#d97706",
        ls="--",
        label="Split cone",
    )
    # 3. 90-deg half-angle -> 1 great circle; non-finite input -> clean no-op
    axs[1].stereonet_small_circle(30.0, 40.0, 90.0, n_pts=65, color="#059669", ls=":")
    axs[1].stereonet_small_circle(float("nan"), 30.0, 20.0)

    spec = json.loads(fig.to_json())

    # Wulff interior circle check
    ax0_curves = spec["axes"][0]["series"][3:]
    assert len(ax0_curves) == 1
    ln0 = ax0_curves[0]["Line"]
    assert ln0["label"] == "Interior cone"
    xs = np.asarray(ln0["x"])
    ys = np.asarray(ln0["y"])
    assert xs[0] == pytest.approx(xs[-1], abs=1e-11)
    assert ys[0] == pytest.approx(ys[-1], abs=1e-11)

    # Fit circumcircle from 3 well-spaced points; every sample on Wulff small circle has identical radius
    p0 = np.array([xs[0], ys[0]])
    p1 = np.array([xs[len(xs) // 3], ys[len(ys) // 3]])
    p2 = np.array([xs[(2 * len(xs)) // 3], ys[(2 * len(ys)) // 3]])
    det = 2.0 * (
        p0[0] * (p1[1] - p2[1]) + p1[0] * (p2[1] - p0[1]) + p2[0] * (p0[1] - p1[1])
    )
    assert abs(det) > 1e-8
    a0, a1, a2 = float(np.dot(p0, p0)), float(np.dot(p1, p1)), float(np.dot(p2, p2))
    cx = (a0 * (p1[1] - p2[1]) + a1 * (p2[1] - p0[1]) + a2 * (p0[1] - p1[1])) / det
    cy = (a0 * (p2[0] - p1[0]) + a1 * (p0[0] - p2[0]) + a2 * (p1[0] - p0[0])) / det
    radii = np.hypot(xs - cx, ys - cy)
    np.testing.assert_allclose(radii, radii[0], atol=1e-9)

    # Schmidt equator-crossing small circle + 90-deg great circle
    ax1_curves = spec["axes"][1]["series"][3:]
    assert len(ax1_curves) == 3  # 2 split segments + 1 great circle
    assert ax1_curves[0]["Line"]["label"] == "Split cone"
    assert ax1_curves[1]["Line"]["label"] is None
    for arc_spec in ax1_curves[:2]:
        arc = arc_spec["Line"]
        r2 = np.asarray(arc["x"]) ** 2 + np.asarray(arc["y"]) ** 2
        assert np.all(r2 <= 1.0 + 1e-11)
        assert r2[0] == pytest.approx(1.0, abs=1e-10)
        assert r2[-1] == pytest.approx(1.0, abs=1e-10)

    _assert_valid_svg(fig.to_svg())
    _assert_valid_pdf(fig.to_pdf())
    _assert_valid_png(fig.to_png(dpi=96.0, backend="cpu"))


def test_ipf_triangle_symmetry_ebsd_colors_and_formats() -> None:
    """Cubic IPF triangle reduces directions by m-3m symmetry, emits EBSD RGB, and renders."""
    fig, axs = plt.subplots(1, 3, figsize=(11.5, 3.8))

    # 1. Fundamental triangle with EBSD RGB coloring and equivalent [1, -2, 3] directions
    dirs = np.array(
        [
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 1.0],
            [1.0, 1.0, 1.0],
            [1.0, -2.0, 3.0],
            [-3.0, -2.0, 1.0],
            [0.0, 0.0, 0.0],
            [float("nan"), 1.0, 1.0],
        ]
    )
    ret0 = axs[0].ipf_triangle(
        dirs,
        fc="#f8fafc",
        direction_labels=["A", "B", "C", "D1", "D2", "Zero", "Nan"],
        label="Cubic grains",
    )
    assert ret0 is axs[0]

    # 2. Schmidt IPF with Pandas DataFrame and uniform color override
    df = pd.DataFrame({"u": [1.0, 1.0], "v": [1.0, 2.0], "w": [2.0, 3.0]})
    ipf_triangle(
        axs[1],
        df,
        kind="schmidt",
        color="#2563eb",
        marker="D",
        s=42.0,
        show_grid=False,
        label_001="001",
        label_101="101",
        label_111="111",
    )

    # 3. Empty / None orientations frame-only without vertex labels
    axs[2].ipf_triangle(None, show_vertex_labels=False, grid_spacing_deg=15.0)

    spec = json.loads(fig.to_json())
    ax0, ax1, ax2 = spec["axes"]

    for ax_spec in (ax0, ax1, ax2):
        assert ax_spec["config"]["aspect"] == pytest.approx(1.0)
        assert ax_spec["config"]["spines"] == {
            "left": False,
            "right": False,
            "top": False,
            "bottom": False,
        }

    # Background polygon patch on axs[0]
    assert len(ax0["patches"]) == 1
    assert "Polygon" in ax0["patches"][0]

    # 5 valid directions emitted as separate EBSD RGB scatter series (zero and NaN skipped)
    scatters0 = [s["Scatter"] for s in ax0["series"] if "Scatter" in s]
    assert len(scatters0) == 5
    assert [sc["label"] for sc in scatters0] == ["Cubic grains", None, None, None, None]

    # Exact Wulff vertex coordinates
    v101_x = math.sqrt(2.0) - 1.0
    v111_c = 0.5 * (math.sqrt(3.0) - 1.0)
    assert (scatters0[0]["x"][0], scatters0[0]["y"][0]) == pytest.approx(
        (0.0, 0.0), abs=1e-11
    )
    assert (scatters0[1]["x"][0], scatters0[1]["y"][0]) == pytest.approx(
        (v101_x, 0.0), abs=1e-11
    )
    assert (scatters0[2]["x"][0], scatters0[2]["y"][0]) == pytest.approx(
        (v111_c, v111_c), abs=1e-11
    )

    # Symmetry-equivalent [1, -2, 3] and [-3, -2, 1] project identically inside sector
    assert scatters0[3]["x"][0] == pytest.approx(scatters0[4]["x"][0], abs=1e-11)
    assert scatters0[3]["y"][0] == pytest.approx(scatters0[4]["y"][0], abs=1e-11)
    for sc in scatters0:
        px, py = sc["x"][0], sc["y"][0]
        assert py >= -1e-11
        assert py <= px + 1e-11
        assert (px + 1.0) ** 2 + py**2 <= 2.0 + 1e-10

    # Standard EBSD RGB key: [001]=Red, [101]=Green, [111]=Blue
    c001, c101, c111 = (
        scatters0[0]["color"],
        scatters0[1]["color"],
        scatters0[2]["color"],
    )
    assert (
        c001["r"] == pytest.approx(1.0, abs=1e-5)
        and c001["g"] < 1e-5
        and c001["b"] < 1e-5
    )
    assert (
        c101["r"] < 1e-5
        and c101["g"] == pytest.approx(1.0, abs=1e-5)
        and c101["b"] < 1e-5
    )
    assert (
        c111["r"] < 1e-5
        and c111["g"] < 1e-5
        and c111["b"] == pytest.approx(1.0, abs=1e-5)
    )

    texts0 = [a["text"] for a in ax0["annotations"]]
    for expected in ("[001]", "[101]", "[111]", "A", "B", "C", "D1", "D2"):
        assert expected in texts0
    assert "Zero" not in texts0 and "Nan" not in texts0

    # Uniform color override batches into a single scatter series
    scatters1 = [s["Scatter"] for s in ax1["series"] if "Scatter" in s]
    assert len(scatters1) == 1
    assert scatters1[0]["marker"] == "Diamond"
    assert len(scatters1[0]["x"]) == 2
    assert [a["text"] for a in ax1["annotations"]] == ["001", "101", "111"]

    # Frame-only panel has no scatter and no annotations
    assert all("Scatter" not in s for s in ax2["series"])
    assert ax2["annotations"] == []

    _assert_valid_svg(fig.to_svg(), expected_text="[111]")
    _assert_valid_pdf(fig.to_pdf())
    _assert_valid_png(fig.to_png(dpi=96.0, backend="cpu"))


def test_stereonet_and_ipf_input_validation() -> None:
    """Invalid kinds, counts, shapes, and mismatched lengths raise clean Python errors."""
    _fig, ax = plt.subplots()

    with pytest.raises(ValueError, match="stereonet kind"):
        ax.stereonet("mercator")
    with pytest.raises(TypeError):
        ax.stereonet(123)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        ax.stereonet(n_pts=1)
    with pytest.raises(TypeError):
        ax.stereonet(n_pts=True)

    with pytest.raises(ValueError):
        ax.stereonet_planes([10.0, 20.0], [30.0])
    with pytest.raises(ValueError):
        ax.stereonet_planes([10.0], dips=None)
    with pytest.raises(TypeError):
        ax.stereonet_planes([True], [False])

    with pytest.raises(ValueError):
        ax.stereonet_poles([10.0, 20.0], [30.0])
    with pytest.raises(ValueError):
        ax.stereonet_poles([10.0, 20.0], [30.0, 40.0], c_values=[1.0])
    with pytest.raises(ValueError):
        ax.stereonet_poles([10.0, 20.0], [30.0, 40.0], point_labels=["only_one"])

    with pytest.raises(ValueError):
        ax.stereonet_small_circle(0.0, 30.0, 15.0, n_pts=1)

    with pytest.raises(ValueError):
        ax.ipf_triangle(n_arc_pts=4)
    with pytest.raises(ValueError):
        ax.ipf_triangle([1.0, 2.0])
    with pytest.raises(ValueError):
        ax.ipf_triangle(np.zeros((2, 4)))
    with pytest.raises(ValueError):
        ax.ipf_triangle(None, direction_labels=["orphan"])
    with pytest.raises(ValueError):
        ax.ipf_triangle([[1.0, 0.0, 0.0], [1.0, 1.0, 1.0]], direction_labels=["one"])


def test_combined_geology_and_ebsd_figure_across_svg_pdf_png() -> None:
    """End-to-end composite Wulff/Schmidt stereonet and IPF figure renders to SVG/PDF/PNG."""
    fig, axs = plt.subplots(1, 3, figsize=(12.0, 4.1))

    # Panel 1: Wulff stereonet with planes, poles, and small circle
    axs[0].stereonet("wulff", grid_spacing_deg=15.0, fc="#ffffff")
    axs[0].stereonet_planes(
        [20.0, 115.0, 240.0],
        [35.0, 62.0, 48.0],
        cycle_colors=True,
        show_poles=True,
        label="Foliation",
    )
    axs[0].stereonet_small_circle(
        35.0, 25.0, 30.0, color="#475569", ls="--", label="30 deg cone"
    )
    axs[0].format(title="Wulff Stereonet")
    axs[0].legend(loc="ll")

    # Panel 2: Schmidt equal-area stereonet with colormap-encoded lineations
    axs[1].stereonet("schmidt", show_azimuth_ticks=True, azimuth_tick_spacing_deg=30.0)
    axs[1].stereonet_poles(
        [15.0, 52.0, 130.0, 205.0, 310.0],
        [22.0, 48.0, 65.0, 35.0, 12.0],
        c=[12.0, 24.0, 38.0, 51.0, 64.0],
        cmap="plasma",
        colorbar=True,
        colorbar_kw={"label": "Strain intensity ($\\gamma$)"},
        label="Lineations",
    )
    axs[1].format(title="Schmidt Equal-Area")

    # Panel 3: Cubic IPF triangle with EBSD colors
    axs[2].ipf_triangle(
        [[0, 0, 1], [1, 0, 1], [1, 1, 1], [1, 1, 2], [1, 2, 3], [2, 3, 5]],
        fc="#f8fafc",
        direction_labels=["[001]", "[101]", "[111]", "[112]", "[123]", "[235]"],
    )
    axs[2].format(title="Cubic IPF Triangle")

    svg = fig.to_svg()
    pdf = fig.to_pdf()
    png = fig.to_png(dpi=110.0, backend="cpu")

    _assert_valid_svg(svg, expected_text="Wulff Stereonet")
    assert "Schmidt Equal-Area" in svg
    assert "Cubic IPF Triangle" in svg
    _assert_valid_pdf(pdf)
    _assert_valid_png(png)
