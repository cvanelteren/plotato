"""Wave 2 behavioral coverage tests for bio dose-response, circos, upset, alignment, and clabel."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import pytest

import plotato as plt
from plotato._extra_primitives_clabel import (
    _coerce_fontsize_pt,
    _contour_polylines,
    _format_bar_value,
    bar_label,
    clabel,
)
from plotato.bio import (
    align_tip_matrix,
    align_tip_values,
    circos,
    dose_response,
    kaplan_meier,
    parse_newick,
    upset,
)
from plotato.bio._cytometry_circos_circos import (
    _normalize_bands,
    _normalize_chromosomes,
    _normalize_ribbons,
    _normalize_tracks,
    _resolve_chrom_ref,
)
from plotato.bio._survival_dose_curve import (
    _extract_dose_curves,
    _parse_dose_curves_container,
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


def test_bio_dose_response_all_input_forms_and_validation() -> None:
    rng = np.random.default_rng(17)
    conc = np.repeat(np.geomspace(1e-3, 1e2, 7), 2)
    resp_a = 5.0 + 95.0 / (1.0 + (conc / 0.2) ** 1.2) + rng.normal(0.0, 1.5, conc.size)
    resp_b = 8.0 + 92.0 / (1.0 + (conc / 2.5) ** 1.1) + rng.normal(0.0, 1.5, conc.size)

    # 1. Mapping curves with dict entries and tuple entries + standalone figure auto-creation
    res1 = dose_response(
        {
            "DrugA": {
                "doses": conc,
                "responses": resp_a,
                "color": "#2563eb",
                "marker": "o",
            },
            "DrugB": (conc, resp_b, "#dc2626", "s"),
        },
        dose_unit="uM",
        error_type="sem",
        title="4PL Mapping",
        refwidth=3.6,
    )
    assert len(res1.fits) == 2
    assert res1.fits[0].ic50 > 0.0 and res1.fits[1].ic50 > res1.fits[0].ic50
    svg1 = res1.fig.to_svg()
    assert "4PL Mapping" in svg1 and "DrugA" in svg1

    # 2. Sequence of tuples & dicts + 2D responses array + sequence-of-sequences + data/group
    fig, axs = plt.subplots(ncols=3, refwidth=2.6)
    res_seq = dose_response(
        axs[0],
        curves=[
            ("C1", conc, resp_a, "#16a34a", "^"),
            {"label": "C2", "dose": conc, "response": resp_b},
        ],
        use_sem=False,
        show_ic50=True,
        legend="ur",
    )
    assert len(res_seq.fits) == 2

    res_2d = dose_response(
        axs[1],
        conc,
        np.vstack([resp_a, resp_b]),
        labels=["Row1", "Row2"],
        colors=["#2563eb", "#7c3aed"],
    )
    assert len(res_2d.fits) == 2

    tbl = {
        "c": np.concatenate([conc, conc]),
        "r": np.concatenate([resp_a, resp_b]),
        "g": ["G1"] * conc.size + ["G2"] * conc.size,
    }
    res_grp = dose_response(axs[2], "c", "r", data=tbl, hue="g", legend=True)
    assert len(res_grp.fits) == 2
    assert "Row1" in fig.to_svg() or "<path" in fig.to_svg()

    # 3. Validation error paths
    with pytest.raises(ValueError, match="error_type"):
        dose_response(axs[0], conc, resp_a, error_type="iqr")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="invalid dose curve mapping"):
        _parse_dose_curves_container({"bad": (conc,)})
    with pytest.raises(ValueError, match="invalid dose curve entry"):
        _parse_dose_curves_container([("only_two", conc)])
    with pytest.raises(TypeError, match="sequence or mapping"):
        _parse_dose_curves_container(123)
    with pytest.raises(ValueError, match="at least one"):
        _parse_dose_curves_container([])
    with pytest.raises(ValueError, match="does not match"):
        _parse_dose_curves_container({"X": (conc, resp_a[:3])})
    with pytest.raises(ValueError, match="requires both"):
        _extract_dose_curves(None, None)
    with pytest.raises(ValueError, match="incompatible"):
        _extract_dose_curves(conc, np.zeros((3, 4)))
    with pytest.raises(ValueError, match="number of dose arrays"):
        _extract_dose_curves([conc, conc], [resp_a])
    with pytest.raises(ValueError, match="non-empty"):
        _extract_dose_curves([], [])

    # Kaplan-Meier stats & types coverage (multi-group, log-rank, risk table, median lines)
    fig_km, ax_km = plt.subplots(refwidth=3.6)
    km_res = kaplan_meier(
        ax_km,
        time=[1.0, 2.5, 4.0, 6.0, 8.0, 1.5, 3.0, 5.5, 7.0, 9.0],
        event=[1, 0, 1, 1, 0, 1, 1, 0, 1, 1],
        group=["Ctrl"] * 5 + ["Treat"] * 5,
        ci=True,
        censor_markers=True,
        median=True,
        logrank=True,
        risk_table=True,
    )
    assert len(km_res.curves) == 2
    assert "Ctrl" in fig_km.to_svg()


def test_bio_circos_upset_and_phylogeny_alignment() -> None:
    # 1. Circos normalization helpers + full plot with bands, multi-format tracks, and ribbons
    bands = _normalize_bands(
        [
            (0.0, 20.0),
            (20.0, 40.0, "#cbd5e1"),
            (40.0, 60.0, "q1", "#94a3b8"),
            {"start": 60.0, "end": 80.0, "name": "q2", "color": "#475569"},
        ]
    )
    assert len(bands) == 4
    with pytest.raises(ValueError, match="cytoband tuple"):
        _normalize_bands([(1.0,)])
    with pytest.raises(TypeError, match="unsupported cytoband"):
        _normalize_bands([123])

    chroms_map, n2i, lbi = _normalize_chromosomes(
        {
            "chr1": {
                "length": 100.0,
                "color": "#2563eb",
                "bands": [(0.0, 50.0, "#93c5fd")],
            },
            "chr2": (80.0, "#16a34a"),
            "chr3": 60.0,
        }
    )
    assert len(chroms_map) == 3 and n2i["chr2"] == 1 and lbi[2] == 60.0
    assert _resolve_chrom_ref(True, n2i) is None
    assert _resolve_chrom_ref(1.0, n2i) == 1
    assert _resolve_chrom_ref(1.5, n2i) is None
    with pytest.raises(ValueError, match="requires 'name'"):
        _normalize_chromosomes([{"color": "#fff"}])
    with pytest.raises(ValueError, match="at least"):
        _normalize_chromosomes([("chr1",)])
    with pytest.raises(TypeError, match="unsupported chromosome"):
        _normalize_chromosomes([42])

    tracks_norm = _normalize_tracks(
        [
            {
                "kind": "bar",
                "radius": (0.72, 0.85),
                "data": {
                    "chr1": ([10.0, 50.0, 90.0], [0.5, 1.2, 0.8]),
                    "chr2": [0.3, 0.9],
                },
                "label": "BarTrk",
                "show_ring_guides": True,
                "alpha": 0.8,
                "vmin": 0.0,
                "vmax": 1.5,
                "baseline": 0.0,
                "bar_width_frac": 0.6,
            },
            {
                "kind": "scatter",
                "r_outer": 0.68,
                "chrom": ["chr1", "chr2"],
                "pos": [25.0, 40.0],
                "value": [1.0, 2.0],
                "color": ["#2563eb", "#dc2626"],
                "s": 4.0,
            },
            {
                "kind": "line",
                "r_inner": 0.42,
                "points": [
                    {"chrom": "chr1", "pos": 10.0, "value": 0.4, "color": "#0f766e"},
                    ("chr2", 20.0, 0.8, "#f59e0b"),
                    ("chr3", 30.0, 0.6),
                ],
            },
        ],
        n2i,
        lbi,
        0.90,
    )
    assert tracks_norm is not None and len(tracks_norm) == 3
    with pytest.raises(TypeError, match="mapping"):
        _normalize_tracks(["bad"], n2i, lbi, 0.90)  # type: ignore[list-item]

    ribs_norm = _normalize_ribbons(
        [
            {
                "src_chrom": "chr1",
                "src_start": 10.0,
                "src_end": 30.0,
                "dst_chrom": "chr2",
                "dst_start": 20.0,
                "dst_end": 40.0,
                "color": "#dc2626",
                "alpha": 0.5,
                "inverted": True,
            },
            ("chr2", 5.0, 25.0, "chr3", 10.0, 30.0, "#16a34a", 0.4, False),
        ],
        n2i,
    )
    assert ribs_norm is not None and len(ribs_norm) == 2
    with pytest.raises(ValueError, match="at least 6"):
        _normalize_ribbons([("chr1", 0.0, 1.0)], n2i)
    with pytest.raises(TypeError, match="unsupported synteny"):
        _normalize_ribbons([123], n2i)

    fig_c, ax_c = plt.subplots(refwidth=3.6)
    layout_c = circos(
        ax_c,
        {
            "chr1": (100.0, "#2563eb"),
            "chr2": (80.0, "#16a34a"),
            "chr3": (60.0, "#dc2626"),
        },
        tracks=[
            {
                "kind": "bar",
                "data": {"chr1": [0.4, 0.9, 0.2], "chr2": [0.6, 0.5]},
                "label": "Score",
                "color": "#0284c7",
            }
        ],
        ribbons=[("chr1", 10.0, 35.0, "chr3", 15.0, 40.0, "#e11d48")],
        legend=True,
    )
    assert layout_c["ribbon_count"] == 1
    assert "chr1" in fig_c.to_svg()

    # 2. UpSet plot from dict of sets + sorting/filtering
    up_res = upset(
        {"SetA": {1, 2, 3, 4, 5}, "SetB": {3, 4, 5, 6, 7}, "SetC": {4, 5, 7, 8, 9}},
        sort_by="degree",
        min_subset_size=1,
        max_subsets=8,
        show_counts=True,
        title="UpSet Demo",
    )
    assert up_res is not None
    assert "SetA" in up_res.fig.to_svg()

    # 3. Phylogeny tip alignment helpers (align_tip_values & align_tip_matrix)
    tree = parse_newick("((Human:0.1,Mouse:0.2):0.3,Zebrafish:0.5);")
    tip_coords = {"Human": (1.0, 0.0), "Mouse": (1.0, 1.0), "Zebrafish": (1.0, 2.0)}
    names_v, xs_v, ys_v, vals_v = align_tip_values(
        tip_coords, {"Human": 1.5, "Zebrafish": 3.0}
    )
    assert (
        names_v == ["Human", "Mouse", "Zebrafish"] and xs_v.size == 3 and ys_v.size == 3
    )
    assert (
        vals_v[0] == pytest.approx(1.5)
        and np.isnan(vals_v[1])
        and vals_v[2] == pytest.approx(3.0)
    )
    pd = pytest.importorskip("pandas")
    df_tips = pd.DataFrame(
        {
            "tip": ["Human", "Mouse", "Zebrafish"],
            "G1": [1.0, 3.0, 5.0],
            "G2": [2.0, 4.0, 6.0],
        }
    )
    names_m, xs_m, ys_m, mat_aligned, col_names = align_tip_matrix(
        tip_coords,
        df_tips,
        tip_col="tip",
        value_cols=["G1", "G2"],
    )
    assert len(names_m) == 3 and xs_m.size == 3 and ys_m.size == 3
    assert (
        mat_aligned.shape == (3, 2) and col_names == ["G1", "G2"] and tree is not None
    )
    # Also exercise NumPy 2D matrix path & missing-column error
    _, _, _, mat_np, cols_np = align_tip_matrix(
        tip_coords,
        np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]),
        tips=["Human", "Mouse", "Zebrafish"],
        value_cols=["A", "B"],
    )
    assert mat_np.shape == (3, 2) and cols_np == ["A", "B"]
    with pytest.raises(KeyError, match="not found"):
        align_tip_matrix(tip_coords, df_tips, tip_col="tip", value_cols=["NO_SUCH_COL"])


def test_extra_primitives_bar_label_and_clabel_all_modes() -> None:
    # _format_bar_value & _coerce_fontsize_pt
    assert (
        _format_bar_value(1.25, "{:.1f}") == "1.2"
        or _format_bar_value(1.25, "{:.1f}") == "1.3"
    )
    assert _format_bar_value(2.5, "%.2f") == "2.50"
    assert _format_bar_value(3.0, ".1f") == "3.0"
    assert _format_bar_value(4.0, lambda v: f"val={int(v)}") == "val=4"
    with pytest.raises(TypeError, match="fmt must be"):
        _format_bar_value(1.0, 123)

    assert _coerce_fontsize_pt(None) == 7.5
    assert _coerce_fontsize_pt("large") == 9.5
    assert _coerce_fontsize_pt("11.5") == 11.5
    assert _coerce_fontsize_pt("notanumber", default=8.0) == 8.0

    # bar_label vertical, horizontal, negative bars, NaN, empty, mismatch error
    fig_b, axs_b = plt.subplots(ncols=2, refwidth=2.8)
    xs = [0.0, 1.0, 2.0]
    hs = [3.5, -1.5, 5.0]
    axs_b[0].bar(xs, hs, color="#2563eb")
    bar_label(axs_b[0], xs, hs, fmt="{:.1f}", color="#0f172a")
    axs_b[1].barh(xs, hs, color="#16a34a")
    bar_label(axs_b[1], xs, hs, horizontal=True, fmt="%.1f")
    bar_label(axs_b[0], [], [])
    bar_label(axs_b[0], [0.0], [np.nan])
    with pytest.raises(ValueError, match="xs length"):
        bar_label(axs_b[0], [0.0, 1.0], [1.0])
    svg_b = fig_b.to_svg()
    assert "3.5" in svg_b and "-1.5" in svg_b

    # _contour_polylines including saddle cases (mask 5 and 10) and NaN cell
    xg = np.linspace(-2.0, 2.0, 16)
    yg = np.linspace(-2.0, 2.0, 16)
    X, Y = np.meshgrid(xg, yg)
    Z = X * Y  # classic saddle produces Marching Squares cases 5 & 10
    Z_nan = Z.copy()
    Z_nan[0, 0] = np.nan
    polys = _contour_polylines(xg, yg, Z_nan, 0.0)
    assert len(polys) >= 1
    assert (
        _contour_polylines(np.array([0.0]), np.array([0.0]), np.array([[1.0]]), 0.5)
        == []
    )

    # clabel from Mappable, dict, (X, Y, Z, levels) tuple, bare 2D array, tricontour, and errors
    fig_c, axs_c = plt.subplots(ncols=3, refwidth=2.6)
    Z_gauss = np.exp(-0.4 * (X**2 + Y**2))
    cs = axs_c[0].contour(X, Y, Z_gauss, levels=[0.2, 0.5, 0.8])
    clabel(
        axs_c[0],
        cs,
        fmt="{:.1f}",
        size="small",
        colors=["#1d4ed8", "#dc2626", "#16a34a"],
    )
    clabel(
        axs_c[1],
        {"x": xg, "y": yg, "z": Z_gauss, "levels": [0.3, 0.6]},
        color="#0f172a",
    )
    clabel(axs_c[1], (X, Y, Z_gauss, [0.4]), fmt="%.2f")
    clabel(axs_c[2], Z_gauss, levels=3, fmt=".1f")

    # Tricontour clabel path
    rng = np.random.default_rng(5)
    tx = rng.uniform(-1.0, 1.0, 30)
    ty = rng.uniform(-1.0, 1.0, 30)
    tz = tx**2 + ty**2
    tcs = axs_c[2].tricontour(tx, ty, tz, levels=[0.3, 0.8])
    clabel(axs_c[2], tcs, fmt="{:.1f}", colors="#7c3aed")

    fig_err, ax_err = plt.subplots(refwidth=2.2)
    with pytest.raises(ValueError, match="no contour series"):
        clabel(ax_err)
    with pytest.raises(ValueError, match="expected 2D"):
        clabel(ax_err, np.array([1.0, 2.0, 3.0]))
    with pytest.raises(ValueError, match="do not match Z shape"):
        clabel(ax_err, (np.arange(3.0), np.arange(3.0), np.zeros((4, 4))))

    svg_c = fig_c.to_svg()
    assert "0.5" in svg_c and "0.3" in svg_c
