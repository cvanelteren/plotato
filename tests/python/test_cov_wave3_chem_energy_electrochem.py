"""Wave 3 behavioral tests for chem/_energy_normalize, _electrochem_common, and _phase_mol_molecule."""

from __future__ import annotations


import numpy as np
import pandas as pd
import pytest

import plotato as plt
from plotato.chem._electrochem_common import (
    _coerce_impedance_arrays,
    _detect_warburg_split_x,
    _polish_cv_peak_labels,
    _polish_nyquist_frequency_labels,
)
from plotato.chem._energy_normalize import (
    EnergyPathway,
    EnergyState,
    _is_1d_iterable,
    _is_columnar_mapping,
    _normalize_pathways,
    _normalize_state,
    _sequence_values,
)
from plotato.chem._phase_mol_molecule import (
    _as_list,
    _col_map_to_rows,
    _make_box_placement,
    _normalize_atom_dict,
    _normalize_atoms,
    _normalize_bond_dict,
    _normalize_bond_order,
    _normalize_bonds,
    _resolve_molecule_placement,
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


def test_chem_energy_normalize_all_input_forms() -> None:
    """_energy_normalize handles EnergyPathway, EnergyState, dicts, 2D arrays, DataFrames, and Narwhals/Polars ducks."""

    class _FakePolarsSeries:
        __module__ = "polars.series"
        dtype = "Float64"
        ndim = 1

        def to_numpy(self):
            return np.array([0.0, 1.5])

        def to_list(self):
            return [0.0, 1.5]

    class _FakeNarwhals:
        def __init__(self, inner: object) -> None:
            self._inner = inner

        def to_native(self):
            return self._inner

    assert _sequence_values(_FakeNarwhals(_FakePolarsSeries())) == [0.0, 1.5]
    assert _is_1d_iterable("str") is False
    assert _is_1d_iterable(_FakePolarsSeries()) is True

    # _normalize_state with 1D ndarray
    st = _normalize_state(np.array(["TS1", 12.5], dtype=object))
    assert st["label"] == "TS1" and st["energy"] == 12.5

    # _is_columnar_mapping edge cases
    assert _is_columnar_mapping({"energy": [[1, 2]]}) is False
    assert _is_columnar_mapping({"energy": [0.0, 1.0], "label": ["A", "B"]}) is True

    # _normalize_pathways: None, Narwhals DataFrame, EnergyPathway, EnergyState, pathway dict, label->energy map, 2D array
    assert _normalize_pathways(None) == []
    df_en = pd.DataFrame(
        {
            "energy": [0.0, 15.0, -5.0],
            "label": ["R", "TS", "P"],
            "sublabel": ["s1", "s2", "s3"],
            "color": ["#2563eb", "#dc2626", "#16a34a"],
        }
    )
    pws_df = _normalize_pathways(_FakeNarwhals(df_en), default_name="Cat")
    assert len(pws_df) == 1 and pws_df[0]["states"][0]["sublabel"] == "s1"

    pw_obj = EnergyPathway(
        [EnergyState(label="R", energy=0.0), EnergyState(label="P", energy=5.0)],
        name="PathA",
        color="#2563eb",
    )
    assert _normalize_pathways(pw_obj)[0]["color"] == "#2563eb"
    assert (
        len(_normalize_pathways(EnergyState(label="Only", energy=1.0))[0]["states"])
        == 1
    )

    pw_dict = _normalize_pathways(
        {"states": [0.0, 10.0], "name": "DictPath", "color": "#dc2626", "ls": "--"}
    )
    assert pw_dict[0]["name"] == "DictPath" and pw_dict[0]["linestyle"] == "--"

    pw_single_state = _normalize_pathways({"energy": 3.5, "label": "Int1"})
    assert pw_single_state[0]["states"][0]["label"] == "Int1"

    pw_lbl_map = _normalize_pathways({"Reactant": 0.0, "Product": -4.0})
    assert [s["label"] for s in pw_lbl_map[0]["states"]] == ["Reactant", "Product"]

    assert _normalize_pathways(np.array([])) == []
    pw_2d = _normalize_pathways(np.array([[0.0, 5.0, -2.0], [0.0, 3.0, -2.0]]))
    assert len(pw_2d) == 2

    with pytest.raises(ValueError):
        _normalize_pathways({"A": [0.0, 1.0], "B": [0.0, 2.0]}, allow_multi=False)


def test_chem_electrochem_common_impedance_bode_and_label_polish() -> None:
    """_electrochem_common coerces impedance arrays (complex/object/2D/errors) and polishes CV/Nyquist labels."""
    with pytest.raises(TypeError):
        _coerce_impedance_arrays(None, None)
    with pytest.raises(ValueError, match="0D"):
        _coerce_impedance_arrays(np.array(1.0 + 2.0j), None)
    with pytest.raises(ValueError):
        _coerce_impedance_arrays(np.zeros((2, 3)), None)
    with pytest.raises(ValueError):
        _coerce_impedance_arrays(np.zeros((2, 2, 2)), None)

    zr0, zi0 = _coerce_impedance_arrays(np.array([], dtype=np.complex128), None)
    assert zr0.size == 0 and zi0.size == 0

    # (1, N) reshaped cleanly
    zr1, zi1 = _coerce_impedance_arrays(np.array([[1.0 + 2.0j, 3.0 + 4.0j]]), None)
    np.testing.assert_allclose(zr1, [1.0, 3.0])

    # Object array with complex, real, and None; plus real-only error
    zr_o, zi_o = _coerce_impedance_arrays(
        np.array([1.0 + 2.0j, 3.0, None], dtype=object), None
    )
    assert zr_o[0] == 1.0 and zi_o[1] == 0.0 and np.isnan(zr_o[2])
    with pytest.raises(ValueError):
        _coerce_impedance_arrays(
            np.array([1.0, 2.0], dtype=object), None, allow_real_only=False
        )
    zr_r, zi_r = _coerce_impedance_arrays(
        np.array([1.0, 2.0]), None, allow_real_only=True
    )
    np.testing.assert_allclose(zi_r, [0.0, 0.0])

    # Warburg detection on short array and monotonic tail
    assert (
        _detect_warburg_split_x(
            np.array([1.0, 2.0, 3.0]), np.array([1.0, 2.0, 3.0]), None
        )
        is None
    )
    assert (
        _detect_warburg_split_x(np.linspace(0, 10, 8), np.linspace(0, 10, 8), None)
        is None
    )

    # End-to-end BodeResult figure/axes properties + CV/Nyquist label polish no-ops
    freqs = np.logspace(0, 4, 25)
    z_eis = (
        10.0
        + 50.0 / (1.0 + 1j * 2.0 * np.pi * freqs * 1e-3)
        + 5.0 * (1.0 - 1j) / np.sqrt(freqs)
    )
    bode_res = plt.chem.bode(freqs, z_eis)
    assert bode_res.figure is bode_res.fig and bode_res.axes is bode_res.axs

    fig, ax = plt.subplots()
    _polish_cv_peak_labels(
        ax,
        ax._id,
        {"anodic_peak": None, "cathodic_peak": None, "e_half": None},
        np.array([0.0, 1.0]),
    )
    _polish_nyquist_frequency_labels(
        ax,
        ax._id,
        {"frequency_callouts": []},
        np.array([1.0, 2.0]),
        np.array([1.0, 2.0]),
        True,
    )


def test_chem_phase_mol_molecule_normalizers_and_placement() -> None:
    """_phase_mol_molecule validates atoms, bonds, column maps, and box placement."""
    with pytest.raises(ValueError):
        _col_map_to_rows({"x": [0.0, 1.0], "y": [0.0]}, "atoms")
    with pytest.raises(ValueError, match="'x' and 'y'"):
        _normalize_atom_dict({"element": "C", "x": 0.0}, 0)
    with pytest.raises(ValueError, match="empty element"):
        _normalize_atom_dict({"element": "  ", "x": 0.0, "y": 0.0}, 0)
    with pytest.raises(TypeError, match="bool"):
        _normalize_atom_dict({"element": "C", "x": 0.0, "y": 0.0, "charge": True}, 0)
    with pytest.raises(ValueError, match="finite"):
        _normalize_bond_order(float("inf"), 0)
    with pytest.raises(ValueError):
        _normalize_bond_dict({"from": 0}, 0)
    with pytest.raises(TypeError):
        _as_list("CO2", "atoms")
    with pytest.raises(TypeError):
        _as_list(42, "atoms")

    # _normalize_atoms with ndarray rows + empty element error
    atoms = _normalize_atoms(
        [
            np.array(["C", 0.0, 0.0], dtype=object),
            np.array(["O", 1.2, 0.0], dtype=object),
        ]
    )
    assert len(atoms) == 2
    with pytest.raises(ValueError, match="empty element"):
        _normalize_atoms([("", 0.0, 0.0)])

    # _normalize_bonds: None, column mapping, empty ndarray, ndarray rows, invalid tuple len
    assert _normalize_bonds(None) is None
    norm_b = _normalize_bonds({"i": [0], "j": [1], "order": [2]})
    assert norm_b is not None and norm_b[0]["from"] == 0 and norm_b[0]["to"] == 1
    assert _normalize_bonds(np.empty((0, 2))) == []
    assert len(_normalize_bonds([np.array([0, 1, 1])])) == 1
    with pytest.raises(ValueError):
        _normalize_bonds([(0,)])

    # _make_box_placement & _resolve_molecule_placement
    assert _make_box_placement(0.0, 0.0, 1.0, 1.0, "data", "box")[0] == "data_box"
    with pytest.raises(ValueError, match="box_coords"):
        _make_box_placement(0.0, 0.0, 1.0, 1.0, "figure", "box")  # type: ignore[arg-type]
    assert (
        _resolve_molecule_placement({"kind": "data_box", "x": 0.0}, None, "axes", None)[
            "kind"
        ]
        == "data_box"
    )
    with pytest.raises(ValueError):
        _resolve_molecule_placement((0.0, 1.0), None, "axes", None)
