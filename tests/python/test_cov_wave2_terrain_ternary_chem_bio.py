"""Wave 2 behavioral coverage tests for terrain, ternary, chem molecule2d/electrochem, and bio tracks/swimmer."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import pytest

import plotato as plt
from plotato.bio import gene_track, swimmer
from plotato.chem import molecule2d
from plotato.chem._electrochem_common import (
    _coerce_1d,
    _coerce_impedance_arrays,
    _detect_warburg_split_x,
)
from plotato.chem._phase_mol_molecule import (
    _normalize_atoms,
    _normalize_bond_order,
    _normalize_bonds,
    _resolve_molecule_placement,
)
from plotato.colors import Colormap
from plotato.scales import SeaLevelNorm
from plotato.ternary import (
    barycentric_to_cartesian,
    cartesian_to_barycentric,
    init_ternary_axes,
    set_ternary_label,
)
from plotato.terrain import (
    LightSource,
    _coerce_lights,
    _coerce_origin_lower,
    _coerce_rgb_u8,
    _resolve_cmap_and_lut,
)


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


def test_terrain_lightsource_all_blends_gradients_and_validation() -> None:
    assert _coerce_origin_lower(None) is False
    assert _coerce_origin_lower("north-up") is False
    assert _coerce_origin_lower("south-up") is True
    with pytest.raises(ValueError, match="origin"):
        _coerce_origin_lower("sideways")

    assert _coerce_lights([(315.0, 45.0), (45.0, 30.0, 0.5)]) == [
        (315.0, 45.0, 1.0),
        (45.0, 30.0, 0.5),
    ]
    with pytest.raises(ValueError, match="each light"):
        _coerce_lights([(315.0,)])

    u8_3 = np.full((6, 6, 3), 128, dtype=np.uint8)
    u8_4, was_u8 = _coerce_rgb_u8(u8_3)
    assert was_u8 is True and u8_4.shape == (6, 6, 4) and u8_4[0, 0, 3] == 255
    flt_4 = np.full((6, 6, 4), 0.5, dtype=np.float64)
    flt_4[0, 0, 0] = np.nan
    out_f, was_u8_f = _coerce_rgb_u8(flt_4)
    assert was_u8_f is False and out_f[0, 0, 3] == 0
    with pytest.raises(ValueError, match="rgb must have shape"):
        _coerce_rgb_u8(np.zeros((6, 6), dtype=np.uint8))

    # _resolve_cmap_and_lut: string, builtin Colormap, custom Colormap, callable mpl cmap, invalid
    assert _resolve_cmap_and_lut("viridis") == ("viridis", None)
    assert _resolve_cmap_and_lut(Colormap(["#2563eb", "#16a34a"]))[1] is not None
    assert (
        _resolve_cmap_and_lut(
            lambda ts: np.column_stack([ts, ts, ts, np.ones_like(ts)])
        )[1]
        is not None
    )
    with pytest.raises(TypeError, match="unsupported colormap"):
        _resolve_cmap_and_lut(123)  # type: ignore[arg-type]

    # LightSource validation, swiss, custom lights, gradient, hillshade, all 4 blends, shade_rgb, shade
    with pytest.raises(ValueError, match="finite"):
        LightSource(azdeg=float("nan"))
    with pytest.raises(ValueError, match="altdeg"):
        LightSource(altdeg=120.0)

    x = np.linspace(-2.0, 2.0, 16)
    y = np.linspace(-2.0, 2.0, 16)
    X, Y = np.meshgrid(x, y)
    elev = 800.0 * np.exp(-0.5 * (X**2 + Y**2)) - 200.0

    ls = LightSource.swiss(azdeg=315.0, altdeg=45.0)
    assert "multidirectional=True" in repr(ls)
    ls_custom = LightSource(lights=[(315.0, 45.0, 0.7), (45.0, 35.0, 0.3)])
    assert "lights=" in repr(ls_custom)

    dz_dx, dz_dy, slope, aspect = ls.gradient(elev, dx=10.0, dy=10.0, origin="lower")
    assert (
        dz_dx.shape == elev.shape
        and np.isfinite(slope).all()
        and np.isfinite(aspect).all()
    )

    hs = ls.hillshade(elev, vert_exag=2.0, fraction=1.2)
    assert (
        hs.shape == elev.shape
        and float(np.nanmin(hs)) >= 0.0
        and float(np.nanmax(hs)) <= 1.0
    )
    with pytest.raises(ValueError, match="fraction"):
        ls.hillshade(elev, fraction=-0.5)

    rgb_base = np.full((16, 16, 3), 0.6, dtype=np.float64)
    for fn in (ls.blend_hsv, ls.blend_overlay, ls.blend_soft_light, ls.blend_multiply):
        blended = fn(rgb_base, hs, fraction=0.9)
        assert blended.shape == (16, 16, 4) and blended.dtype == np.float64

    s_rgb = ls.shade_rgb(
        u8_3[:16, :16] if False else np.full((16, 16, 3), 180, dtype=np.uint8),
        elev,
        blend_mode="soft",
    )
    assert s_rgb.shape == (16, 16, 4) and s_rgb.dtype == np.uint8

    shaded = ls.shade(
        elev,
        cmap="topo_hypsometric",
        norm=SeaLevelNorm(vmin=-300.0, vmax=900.0),
        blend_mode="overlay",
        nodata=-9999.0,
    )
    assert shaded.shape == (16, 16, 4) and shaded.dtype == np.float64


def test_ternary_barycentric_transforms_and_labels() -> None:
    # Scalar, 1D, and 2D (triggers pure-Python numpy fallback!) roundtrips
    xs_0, ys_0 = barycentric_to_cartesian(1.0, 0.0, 0.0, scale=1.0)
    assert float(xs_0) == pytest.approx(0.5)
    t0, l0, r0 = cartesian_to_barycentric(xs_0, ys_0, scale=1.0)
    assert (
        float(t0) == pytest.approx(1.0)
        and float(l0) == pytest.approx(0.0, abs=1e-9)
        and float(r0) == pytest.approx(0.0, abs=1e-9)
    )

    t2d = np.array([[60.0, 20.0], [10.0, 80.0]])
    l2d = np.array([[20.0, 50.0], [40.0, 10.0]])
    r2d = 100.0 - t2d - l2d
    x2d, y2d = barycentric_to_cartesian(t2d, l2d, r2d, scale=100.0)
    tb, lb, rb = cartesian_to_barycentric(x2d, y2d, scale=100.0)
    assert np.allclose(tb, t2d) and np.allclose(lb, l2d) and np.allclose(rb, r2d)

    # Ternary axes init & vertex label sides + dark theme + invalid side error
    fig, ax = plt.subplots(refwidth=3.2, theme="dark")
    init_ternary_axes(ax, scale=100.0, nticks=5, tlabel="Fe", llabel="Cr", rlabel="Ni")
    set_ternary_label(ax, "top", "TopV")
    set_ternary_label(ax, "left", "LeftV")
    set_ternary_label(ax, "right", "RightV")
    with pytest.raises(ValueError, match="Unknown ternary label side"):
        set_ternary_label(ax, "bottom", "Bad")
    svg = fig.to_svg()
    assert "TopV" in svg and "LeftV" in svg and "RightV" in svg


def test_chem_molecule2d_and_bio_gene_track_swimmer() -> None:
    pd = pytest.importorskip("pandas")

    # Bond order & atom/bond normalization across dict, DataFrame, ndarray, and error cases
    assert _normalize_bond_order(1.5, 0) == "aromatic"
    assert _normalize_bond_order(2.0, 0) == 2
    assert _normalize_bond_order("wedge", 0) == "wedge"
    with pytest.raises(TypeError):
        _normalize_bond_order(True, 0)
    with pytest.raises(ValueError):
        _normalize_bond_order(4, 0)
    with pytest.raises(ValueError):
        _normalize_bond_order(2.3, 0)
    with pytest.raises(TypeError):
        _normalize_bond_order([], 0)

    df_atoms = pd.DataFrame(
        {
            "element": ["C", "C", "O"],
            "x": [0.0, 1.2, 2.4],
            "y": [0.0, 0.7, 0.0],
            "charge": [0, 0, -1],
            "explicit_hydrogens": [3, 2, 0],
            "show_label": [False, False, True],
        }
    )
    norm_a = _normalize_atoms(df_atoms)
    assert len(norm_a) == 3 and norm_a[2]["charge"] == -1
    norm_a_col = _normalize_atoms(
        {"symbol": ["C", "N"], "x": [0.0, 1.0], "y": [0.0, 0.0], "label": ["C1", "NH2"]}
    )
    assert len(norm_a_col) == 2
    norm_a_t4 = _normalize_atoms([("O", 0.0, 0.0, {"charge": -1})])
    assert norm_a_t4[0]["charge"] == -1
    with pytest.raises(ValueError, match="cannot be None"):
        _normalize_atoms(None)
    with pytest.raises(ValueError, match="must contain 'element'"):
        _normalize_atoms([{"x": 0.0, "y": 0.0}])
    with pytest.raises(ValueError, match="invalid atom"):
        _normalize_atoms([("C", 0.0)])

    norm_b_np = _normalize_bonds(np.array([[0, 1, 1], [1, 2, 2]]))
    assert norm_b_np is not None and len(norm_b_np) == 2
    norm_b_df = _normalize_bonds(
        pd.DataFrame({"from": [0, 1], "to": [1, 2], "order": [1, 1.5]})
    )
    assert norm_b_df is not None and norm_b_df[1]["order"] == "aromatic"  # type: ignore[index]
    with pytest.raises(ValueError, match="shape"):
        _normalize_bonds(np.zeros((2, 4)))

    # Placement resolution variants & errors
    assert _resolve_molecule_placement(None, (0.5, 0.5, 0.4, 0.4), "data", None) == (
        "axes_inset",
        [0.5, 0.5, 0.4, 0.4],
    )
    assert _resolve_molecule_placement(
        {"x": 0.0, "y": 0.0, "width": 2.0, "height": 1.0}, None, "data", None
    ) == ("data_box", 0.0, 0.0, 2.0, 1.0)
    assert _resolve_molecule_placement(
        {"bounds_frac": [0.1, 0.1, 0.3, 0.3]}, None, "data", None
    ) == ("axes_inset", [0.1, 0.1, 0.3, 0.3])
    with pytest.raises(ValueError, match="at most one"):
        _resolve_molecule_placement((0, 0, 1, 1), (0, 0, 1, 1), "data", None)
    with pytest.raises(ValueError, match="width and height"):
        _resolve_molecule_placement((0, 0, 0, 1), None, "data", None)

    fig, axs = plt.subplots(ncols=2, refwidth=2.8)
    molecule2d(
        axs[0],
        "caffeine",
        show_title=True,
        color_bonds_by_atom=True,
        halo_color="#ffffff",
    )
    molecule2d(
        axs[1],
        {
            "atoms": [("C", 0.0, 0.0), ("O", 1.2, 0.0)],
            "bonds": [(0, 1, 2)],
            "name": "CO",
            "formula": "CO",
        },
        inset=(0.55, 0.55, 0.38, 0.38),
        box_facecolor="#f8fafc",
        box_edgecolor="#64748b",
        show_title=True,
    )
    with pytest.raises(ValueError, match="unknown molecule preset"):
        molecule2d(axs[0], "unobtainium")
    with pytest.raises(ValueError, match="Cannot pass 'bonds'"):
        molecule2d(axs[0], "benzene", bonds=[(0, 1)])
    with pytest.raises(ValueError, match="dash_count"):
        molecule2d(axs[0], "water", dash_count=0)

    assert "H" in plt._plotato.format_chem_formula("H2SO4")
    zr_e, zi_e = _coerce_impedance_arrays(np.array([10.0 - 5.0j, 20.0 - 15.0j]))
    assert zr_e.tolist() == [10.0, 20.0] and zi_e.tolist() == [-5.0, -15.0]
    assert _coerce_1d([1, 2, 3]).tolist() == [1.0, 2.0, 3.0]
    split = _detect_warburg_split_x(
        np.linspace(1.0, 50.0, 20),
        np.linspace(0.0, 25.0, 20),
        {"center_x": 20.0, "radius": 10.0},
    )
    assert split == pytest.approx(28.5)
    # Auto-detect without Randles fit (peak then valley then Warburg tail)
    yc_auto = np.array([0.0, 5.0, 9.0, 12.0, 10.0, 6.0, 3.0, 2.0, 4.0, 7.0, 11.0, 16.0])
    xc_auto = np.linspace(1.0, 30.0, yc_auto.size)
    split_auto = _detect_warburg_split_x(xc_auto, yc_auto, None)
    assert split_auto is not None and split_auto > 10.0
    assert "<path" in fig.to_svg() or "<line" in fig.to_svg()

    # Bio gene_track & swimmer plot coverage
    import pandas as pd

    fig_bio, axs_bio = plt.subplots(ncols=2, refwidth=3.2, sharey=False)
    exons_df = pd.DataFrame(
        {
            "start": [100.0, 260.0, 400.0, 520.0],
            "end": [180.0, 340.0, 450.0, 590.0],
            "kind": ["5utr", "cds", "cds", "3utr"],
        }
    )
    juncs_df = pd.DataFrame(
        {
            "start": [180.0, 340.0],
            "end": [260.0, 400.0],
            "count": [42, 18],
            "label": ["J1", "J2"],
        }
    )
    cov_df = pd.DataFrame(
        {
            "pos": np.linspace(100.0, 600.0, 40),
            "depth": 10.0 + 8.0 * np.sin(np.linspace(0.0, 4.0, 40)) ** 2,
        }
    )
    gene_track(
        axs_bio[0],
        exons_df,
        strand="-",
        junctions=juncs_df,
        coverage=cov_df,
        gene_name="TP53",
        legend=True,
    )
    # Also exercise tuple/ndarray/mapping normalizers in gene_track
    fig_gt2, ax_gt2 = plt.subplots(figsize=(3.0, 2.0))
    gene_track(
        ax_gt2,
        np.array([[10.0, 40.0], [70.0, 110.0]]),
        junctions=[{"start": 40.0, "end": 70.0, "count": 12}],
        coverage={"x": [10.0, 60.0, 110.0], "y": [5.0, 20.0, 8.0]},
        strand="+",
        gene_name="BRCA1",
    )
    assert "BRCA1" in fig_gt2.to_svg()

    patients = pd.DataFrame(
        {
            "patient_id": ["P1", "P2", "P3"],
            "duration": [14.0, 9.5, 6.0],
            "cohort": ["CR", "PR", "SD"],
            "ongoing": [True, False, False],
        }
    )
    events_df = pd.DataFrame(
        {
            "patient_id": ["P1", "P1", "P2"],
            "time": [3.0, 7.0, 4.0],
            "kind": ["PR", "CR", "PD"],
            "label": ["Partial", "Complete", "Progression"],
        }
    )
    sw_res = swimmer(
        axs_bio[1],
        "duration",
        patient_ids="patient_id",
        categories="cohort",
        ongoing="ongoing",
        events=events_df,
        data=patients,
        sort_by_duration=True,
        legend=True,
    )
    assert sw_res is not None
    # Also cover dict-list swimmer input + tuple/dict event normalization
    fig_sw2, ax_sw2 = plt.subplots(figsize=(3.0, 2.0))
    sw2 = swimmer(
        ax_sw2,
        [
            {
                "patient_id": "A",
                "duration": 10.0,
                "cohort": "Arm1",
                "ongoing": True,
                "events": [(2.0, "PR"), {"time": 5.0, "kind": "CR", "label": "C"}],
            },
            {"patient_id": "B", "duration": 5.0, "cohort": "Arm2", "ongoing": False},
        ],
    )
    assert sw2 is not None and "A" in fig_sw2.to_svg()
    svg_bio = fig_bio.to_svg()
    assert "TP53" in svg_bio and "P1" in svg_bio
