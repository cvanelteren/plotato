"""Wave 3 behavioral tests for bio survival/dose, clinical swimmer, genomics tracks/upset, and phylogeny align."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import plotato as plt
from plotato.bio._clinical_swimmer import (
    _group_events_by_patient,
    _normalize_single_event,
    swimmer,
)
from plotato.bio._genomics_tracks import (
    _alphabet_symbols,
    _normalize_coverage,
    _normalize_exons,
    _normalize_junctions,
)
from plotato.bio._genomics_upset import _parse_upset_memberships, upset
from plotato.bio._phylogeny_align import (
    align_tip_matrix,
    align_tip_values,
)
from plotato.bio._survival_dose_stats import (
    _build_km_groups_from_vectors,
    _extract_km_groups,
    _is_km_group_mapping,
    _is_km_group_sequence,
    fit_hill_4pl,
    logrank_test,
)
from plotato.bio._survival_dose_types import (
    DoseResponseResult,
    _coerce_events_and_mask,
    _ordered_group_indices,
    _resolve_label_override,
    _resolve_per_group_mapping,
)


@pytest.fixture(autouse=True)
def _restore_current_figure():
    """Preserve plotato.figure._CURRENT_FIGURE identity across every test."""
    import importlib

    fig_mod = importlib.import_module("plotato.figure")
    prev = fig_mod._CURRENT_FIGURE
    try:
        yield
    finally:
        fig_mod._CURRENT_FIGURE = prev


def test_bio_survival_dose_types_and_stats_edge_cases() -> None:
    """Survival and dose-response types, event coercion, KM extractors, logrank, and Hill fit validation work."""
    # Event coercion: float array, object array with bool/int/str/missing/invalid
    ev_f, mask_f = _coerce_events_and_mask(np.array([1.0, 0.0, np.nan]))
    assert ev_f.tolist() == [True, False, False] and mask_f.tolist() == [
        True,
        True,
        False,
    ]

    ev_o, mask_o = _coerce_events_and_mask(
        np.array([True, 1, "event", "na", None, object()], dtype=object)
    )
    assert ev_o[:3].tolist() == [True, True, True] and mask_o[3:5].tolist() == [
        False,
        False,
    ]
    with pytest.raises(ValueError):
        _coerce_events_and_mask(np.array(["maybe_event"], dtype=object))

    # _ordered_group_indices with bytes, missing, and pandas Categorical
    cat_s = pd.Categorical(["B", "A", "B"], categories=["A", "B"], ordered=True)
    ord_cat = _ordered_group_indices(cat_s)
    assert [k for k, _ in ord_cat] == ["A", "B"]
    ord_b = _ordered_group_indices([b"X", None, b"Y"])
    assert [k for k, _ in ord_b] == ["X", "Y"]

    # _resolve_per_group_mapping & _resolve_label_override
    assert (
        _resolve_per_group_mapping({"Arm A": "#2563eb"}, 0, "Arm A", "Arm A", 1)
        == "#2563eb"
    )
    assert _resolve_per_group_mapping(np.array([[1.0, 0.0, 0.0]]), 0, "A", "A", 1) == (
        1.0,
        0.0,
        0.0,
    )
    assert _resolve_per_group_mapping(123, 0, "A", "A", 1) is None
    assert _resolve_label_override("OnlyFirst", 0, "k", "def") == "OnlyFirst"
    assert _resolve_label_override({"k": "Renamed"}, 0, "k", "def") == "Renamed"
    assert _resolve_label_override(["L0"], 0, "k", "def") == "L0"

    # KM group container detection, parsing, and validation errors
    assert _is_km_group_sequence([]) is False
    assert _is_km_group_sequence([{"times": [1, 2], "events": [1, 0]}]) is True
    assert _is_km_group_mapping({"A": {"times": [1, 2], "events": [1, 0]}}) is True
    grps = _extract_km_groups(
        (),
        groups={"ArmA": {"times": [1.0, 2.0, 3.0], "events": [1, 0, 1]}},
    )
    assert len(grps) == 1
    grps_seq = _extract_km_groups(
        (),
        groups=[
            {"label": "G1", "times": [1.0, 3.0], "events": [1, 1], "color": "#2563eb"}
        ],
    )
    assert len(grps_seq) == 1

    with pytest.raises(ValueError):
        _extract_km_groups((), groups=[])
    with pytest.raises(TypeError):
        _extract_km_groups((), groups=123)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        _build_km_groups_from_vectors([1.0, 2.0], [1])
    with pytest.raises(ValueError, match="non-negative"):
        _build_km_groups_from_vectors([-1.0, 2.0], [1, 1])
    with pytest.raises(ValueError):
        _build_km_groups_from_vectors([1.0, 2.0], [1, 1], ["A"])
    with pytest.raises(ValueError):
        _build_km_groups_from_vectors([1.0, 2.0], [1, 1], [None, None])
    with pytest.raises(ValueError):
        logrank_test([(1.0,)])  # type: ignore[list-item]
    with pytest.raises(ValueError):
        fit_hill_4pl([1.0, 10.0], [0.5])

    # Kaplan-Meier & Dose-Response result properties / repr / predict non-positive
    km = plt.bio.kaplan_meier([1.0, 2.5, 4.0, 6.0], [1, 0, 1, 1], risk_table=True)
    assert km.figure is km.fig and km.axes is km.ax and km.risk_axes is km.risk_ax
    assert "KaplanMeierResult" in repr(km)

    dr = plt.bio.dose_response(
        [0.01, 0.1, 1.0, 10.0, 100.0], [98.0, 90.0, 50.0, 12.0, 4.0]
    )
    assert dr.figure is dr.fig and dr.axes is dr.ax and dr.ic50 > 0.0
    assert len(list(dr)) == 1 and len(dr.to_dicts()) == 1
    assert np.isnan(dr.fits[0].predict(-1.0))

    empty_dr = DoseResponseResult(fig=dr.fig, ax=dr.ax, fits=[])
    with pytest.raises(IndexError):
        _ = empty_dr.ic50


def test_bio_clinical_swimmer_genomics_tracks_upset_and_phylogeny_align() -> None:
    """Swimmer events, genomics normalizers, upset memberships, and phylogeny alignment cover edge cases."""
    # Swimmer single event & grouping edge cases
    assert _normalize_single_event(None) is None
    assert _normalize_single_event({"time": None, "kind": "CR"}) is None
    assert _normalize_single_event((None, "CR")) is None
    with pytest.raises(ValueError, match="time"):
        _normalize_single_event({"kind": "CR"})
    with pytest.raises(ValueError, match="kind"):
        _normalize_single_event({"time": 2.0})
    with pytest.raises(ValueError):
        _normalize_single_event((1.0,))
    with pytest.raises(TypeError):
        _normalize_single_event(123)

    assert _group_events_by_patient({"P1": [(2.0, "CR")]}, ["P1", "P2"])[1] == []
    assert _group_events_by_patient([], ["P1"]) == [[]]
    assert (
        _group_events_by_patient(
            [{"patient": "P1", "time": 3.0, "kind": "PR"}], ["P1"]
        )[0][0]["kind"]
        == "PR"
    )
    assert _group_events_by_patient([(1.0, "CR")], ["P1"])[0][0]["kind"] == "CR"
    with pytest.raises(TypeError):
        _group_events_by_patient("bad", ["P1"])
    with pytest.raises(ValueError):
        _group_events_by_patient([[(1.0, "CR")]], ["P1", "P2"])

    df_sw = pd.DataFrame(
        {
            "patient": ["P1", "P2"],
            "duration": [8.0, 12.0],
            "start": [0.0, 1.0],
            "ongoing": [True, False],
            "cohort": ["A", "B"],
        }
    )
    fig_sw, ax_sw = plt.subplots()
    swimmer(ax_sw, df_sw, colors=["#2563eb", "#dc2626"])
    assert fig_sw.to_svg().startswith("<svg")

    # Genomics track normalizers
    assert _normalize_exons(np.empty((0, 2))) == []
    assert len(_normalize_exons(pd.DataFrame({"c1": [10, 40], "c2": [25, 60]}))) == 2
    assert len(_normalize_exons([{"start": 1, "end": 5, "kind": "cds"}])) == 1
    with pytest.raises(ValueError):
        _normalize_exons(pd.DataFrame({"only_one": [1]}))
    with pytest.raises(ValueError):
        _normalize_exons(np.array([1.0, 2.0]))
    with pytest.raises(ValueError):
        _normalize_exons([(1.0,)])

    assert _normalize_junctions(np.empty((0, 3))) == []
    assert (
        len(_normalize_junctions(pd.DataFrame({"a": [10], "b": [50], "c": [12]}))) == 1
    )
    assert len(_normalize_junctions(np.array([[10, 50, 12]]))) == 1
    with pytest.raises(ValueError):
        _normalize_junctions(pd.DataFrame({"a": [10], "b": [50]}))
    with pytest.raises(ValueError):
        _normalize_junctions(np.array([[10, 50]]))
    with pytest.raises(ValueError):
        _normalize_junctions([(10, 50)])

    assert _normalize_coverage(np.empty((0, 2)), None, None)[0].size == 0
    assert _normalize_coverage(np.array([[1, 2, 3], [5, 10, 7]]), None, None)[
        0
    ].tolist() == [1.0, 2.0, 3.0]
    assert _normalize_coverage(pd.DataFrame({"p": [1, 2], "d": [3, 4]}), None, None)[
        0
    ].tolist() == [1.0, 2.0]
    assert _normalize_coverage(None, [1, 2], [5, 6])[0].tolist() == [1.0, 2.0]
    with pytest.raises(ValueError):
        _normalize_coverage({"only": [1, 2]}, None, None)
    with pytest.raises(ValueError):
        _normalize_coverage(pd.DataFrame({"only": [1, 2]}), None, None)
    with pytest.raises(ValueError):
        _normalize_coverage(np.ones((3, 3)), None, None)
    assert _alphabet_symbols("dna") == ["A", "C", "G", "T"]
    assert _alphabet_symbols("rna") == ["A", "C", "G", "U"]
    assert _alphabet_symbols("XYZ") == ["X", "Y", "Z"]
    assert _alphabet_symbols(["P", "Q"]) == ["P", "Q"]

    # UpSet memberships parsing & rendering with fig/wspace/dpi/theme
    names_u, masks_u, bits_u = _parse_upset_memberships(
        [["A", None, "", "B"], ["A", "C"]],
        set_names=["A", "B"],
    )
    assert names_u == ["A", "B"] and (masks_u is not None or bits_u is not None)
    with pytest.raises(ValueError):
        _parse_upset_memberships(np.zeros((2, 65), dtype=bool), None)
    with pytest.raises(TypeError):
        _parse_upset_memberships([123], None)  # type: ignore[list-item]

    fig_u = plt.figure(figsize=(5.5, 3.6))
    upset({"A": [1, 2, 3], "B": [2, 3, 4]}, fig=fig_u, wspace=0.1, dpi=96)
    assert fig_u.to_svg().startswith("<svg")

    # Phylogeny align_tip_values & align_tip_matrix
    tree = plt.bio.parse_newick("((A:1,B:1):1,C:2);")
    fig_p, ax_p = plt.subplots()
    phylo_res = plt.bio.phylo_tree(ax_p, "((A:1,B:1):1,C:2);")
    assert phylo_res is not None
    df_tips = pd.DataFrame({"score": [1.0, 2.0, 3.0]}, index=["A", "B", "C"])
    t_names, _xs, _ys, t_vals = align_tip_values(phylo_res, df_tips)
    assert len(t_names) == 3 and t_vals.size == 3
    # Non-numeric string values fallback
    _, _, _, t_strs = align_tip_values(phylo_res, ["low", "mid", "high"])
    assert t_strs.tolist() == ["low", "mid", "high"]
    with pytest.raises(KeyError):
        align_tip_values(phylo_res, df_tips, value_col="missing")
    with pytest.raises(ValueError):
        align_tip_values(phylo_res, [1.0, 2.0])
    with pytest.raises(ValueError):
        align_tip_matrix(phylo_res, np.array([1.0, 2.0, 3.0]))
    assert tree is not None
