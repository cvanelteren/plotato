"""Dataclasses and input normalization helpers for reaction energy diagrams."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, TypeAlias

import numpy as np

from ..axes import _coerce_single_color
from ..data import (
    _is_duckdb_relation,
    _is_narwhals_object,
    _is_pandas_dataframe,
    _is_polars_dataframe,
    _is_polars_series,
    _is_pyarrow_table,
)
from ._common import (
    is_missing_scalar as _is_missing,
)
from ._common import (
    mapping_get as _mapping_get,
)

ConnectorStyle: TypeAlias = Literal[
    "dashed", "solid", "smooth", "hermite", "spline", "cubic", "pes", "curve", "--", "-"
]

_DEFAULT_YLABEL = r"Free energy ($\Delta G$, kcal/mol)"
_DEFAULT_ENERGY_LABEL = "Free energy"
_DEFAULT_ENERGY_SYMBOL = r"\Delta G"
_DEFAULT_UNITS = "kcal/mol"

_PATHWAY_DICT_KEYS = frozenset({"states", "name", "color", "linestyle", "ls"})
_STATE_DICT_KEYS = frozenset(
    {
        "label",
        "name",
        "state",
        "energy",
        "y",
        "value",
        "position",
        "x",
        "coord",
        "is_transition_state",
        "ts",
        "transition_state",
        "sublabel",
        "color",
    }
)
_ENERGY_COLS = (
    "energy",
    "energies",
    "y",
    "value",
    "values",
    "g",
    "dg",
    "delta_g",
    "free_energy",
    "enthalpy",
    "e",
)
_LABEL_COLS = ("label", "labels", "state", "states", "name", "species")
_POS_COLS = (
    "position",
    "positions",
    "x",
    "coord",
    "coords",
    "coordinate",
    "coordinates",
    "step",
)
_TS_COLS = ("is_transition_state", "ts", "transition_state", "is_ts")
_SUBLABEL_COLS = ("sublabel", "sublabels", "subtitle", "note")
_COLOR_COLS = ("color", "colors", "c")
_PATHWAY_COLS = ("pathway", "pathways", "route", "path", "series", "group")


@dataclass
class EnergyState:
    """Stationary point along a reaction coordinate energy diagram.

    Attributes
    ----------
    label : str
        Chemical species or stationary-point label (e.g. ``"SM"``, ``"TS1"``).
    energy : float
        Relative energy value in the diagram's energy units (e.g. kcal/mol or
        kJ/mol).
    position : float or None, default None
        Optional explicit x-coordinate along the reaction coordinate. When
        ``None``, states are placed at sequential integer indices ``0, 1, ...``.
    color : str, tuple of float, or None, default None
        Optional per-state override color (hex string, named color, or RGB/RGBA
        tuple) overriding the pathway color.
    sublabel : str or None, default None
        Optional secondary annotation line placed beneath ``label``.
    is_transition_state : bool, default False
        When ``True``, marks the state as a transition state (automatically
        appending a double-dagger symbol if ``show_transition_state_dagger`` is
        enabled in :func:`energy_diagram`).
    """

    label: str
    energy: float
    position: float | None = None
    color: Any = None
    sublabel: str | None = None
    is_transition_state: bool = False


@dataclass
class EnergyPathway:
    """Ordered sequence of stationary states forming one reaction pathway.

    Attributes
    ----------
    states : sequence of EnergyState, Mapping, or tuple
        Ordered states along this reaction pathway, each accepted by
        :func:`energy_diagram` (``EnergyState``, state dict, or tuple).
    name : str or None, default None
        Pathway legend name (e.g. ``"Catalyzed"`` or ``"Uncatalyzed"``).
    color : str, tuple of float, or None, default None
        Pathway color as a hex string, named color, or RGB/RGBA tuple.
    linestyle : str, default 'solid'
        Connector line style for this pathway (e.g. ``'solid'``, ``'dashed'``).
    """

    states: Sequence[Any]
    name: str | None = None
    color: Any = None
    linestyle: str = "solid"


@dataclass
class EnergyBracket:
    """Vertical double-headed energy-difference bracket between two states.

    Attributes
    ----------
    from_state : int or str
        Reference starting state specified by 0-based index or exact state
        ``label`` within ``pathway``.
    to_state : int or str
        Target state specified by 0-based index or exact state ``label`` within
        ``pathway``.
    pathway : int or str, default 0
        Pathway selector by 0-based index or exact pathway ``name``.
    label : str or None, default None
        Custom annotation text placed next to the bracket. When ``None``, the
        signed energy difference is formatted automatically.
    x_offset : float, default 0.0
        Horizontal offset in reaction-coordinate units from ``to_state``. When
        ``0.0``, :func:`energy_diagram` automatically nudges the bracket to
        avoid colliding with state labels.
    """

    from_state: int | str
    to_state: int | str
    pathway: int | str = 0
    label: str | None = None
    x_offset: float = 0.0


StateInput: TypeAlias = (
    EnergyState
    | Mapping[str, Any]
    | tuple[str, float]
    | tuple[str, float, bool]
    | tuple[str, float, float]
    | tuple[str, float, bool, float]
)
PathwayInput: TypeAlias = EnergyPathway | Mapping[str, Any] | Sequence[StateInput]
BracketInput: TypeAlias = (
    EnergyBracket
    | Mapping[str, Any]
    | tuple[int | str, int | str]
    | tuple[int | str, int | str, str | None]
    | tuple[int | str, int | str, str | None, float]
)


def _is_scalar_number(val: Any) -> bool:
    return isinstance(val, (int, float, np.number)) and not isinstance(
        val, (bool, np.bool_)
    )


def _is_scalar_or_missing(val: Any) -> bool:
    return _is_missing(val) or _is_scalar_number(val)


def _coerce_float(val: Any) -> float:
    if _is_missing(val):
        return float("nan")
    if isinstance(val, (bool, np.bool_)):
        raise TypeError(f"Expected numeric energy or position, got bool: {val!r}")
    return float(val)


def _is_single_color_spec(val: Any) -> bool:
    if val is None or isinstance(val, str):
        return True
    if isinstance(val, np.ndarray):
        return val.ndim == 1 and val.size in (3, 4)
    return (
        isinstance(val, (tuple, list))
        and len(val) in (3, 4)
        and all(_is_scalar_number(v) for v in val)
    )


def _sequence_values(obj: Any) -> list[Any]:
    if _is_narwhals_object(obj) and (native := obj.to_native()) is not obj:
        return _sequence_values(native)
    if _is_polars_series(obj):
        return list(obj.to_list())
    if hasattr(obj, "to_pylist") and callable(obj.to_pylist):
        pylist: Any = obj.to_pylist()
        return list(pylist)
    if isinstance(obj, np.ndarray):
        raw_list = obj.tolist()
        return list(raw_list) if isinstance(raw_list, list) else [raw_list]
    if (
        hasattr(obj, "tolist")
        and callable(obj.tolist)
        and not isinstance(obj, (list, tuple))
    ):
        res = obj.tolist()
        return list(res) if isinstance(res, list) else [res]
    return list(obj)


def _is_1d_iterable(val: Any) -> bool:
    if isinstance(val, (str, bytes, Mapping)):
        return False
    if _is_polars_series(val) or isinstance(val, np.ndarray):
        return getattr(val, "ndim", 1) == 1
    return isinstance(val, Sequence) or (
        hasattr(val, "tolist") and not hasattr(val, "columns")
    )


def _normalize_state(item: Any) -> dict[str, Any]:
    if isinstance(item, EnergyState):
        out: dict[str, Any] = {
            "label": "" if _is_missing(item.label) else str(item.label),
            "energy": _coerce_float(item.energy),
            "is_transition_state": bool(item.is_transition_state),
        }
        if item.position is not None:
            out["position"] = _coerce_float(item.position)
        if item.sublabel is not None and str(item.sublabel).strip():
            out["sublabel"] = str(item.sublabel)
        if item.color is not None:
            out["color"] = _coerce_single_color(item.color)
        return out

    if isinstance(item, Mapping):
        if (raw_e := _mapping_get(item, "energy", "y", "value")) is None and not any(
            k in item for k in ("energy", "y", "value")
        ):
            raise ValueError("Energy state dict must contain an 'energy' key")
        raw_lbl = _mapping_get(item, "label", "name", "state")
        out = {
            "label": "" if _is_missing(raw_lbl) else str(raw_lbl),
            "energy": _coerce_float(raw_e),
        }
        raw_pos = _mapping_get(item, "position", "x", "coord")
        if raw_pos is not None and not _is_missing(raw_pos):
            out["position"] = _coerce_float(raw_pos)
        raw_ts = _mapping_get(item, "is_transition_state", "ts", "transition_state")
        if raw_ts is not None:
            out["is_transition_state"] = False if _is_missing(raw_ts) else bool(raw_ts)
        raw_sub = item.get("sublabel")
        if raw_sub is not None and not _is_missing(raw_sub) and str(raw_sub).strip():
            out["sublabel"] = str(raw_sub)
        if item.get("color") is not None:
            out["color"] = _coerce_single_color(item["color"])
        return out

    if isinstance(item, np.ndarray) and item.ndim == 1:
        item = tuple(item.tolist())
    if isinstance(item, (tuple, list)) and len(item) in (2, 3, 4):
        out = {
            "label": "" if _is_missing(item[0]) else str(item[0]),
            "energy": _coerce_float(item[1]),
        }
        if len(item) == 3:
            if isinstance(item[2], (bool, np.bool_)):
                out["is_transition_state"] = bool(item[2])
            elif not _is_missing(item[2]):
                out["position"] = _coerce_float(item[2])
        elif len(item) == 4:
            out["is_transition_state"] = (
                False if _is_missing(item[2]) else bool(item[2])
            )
            if not _is_missing(item[3]):
                out["position"] = _coerce_float(item[3])
        return out

    if _is_scalar_or_missing(item):
        return {"label": "", "energy": _coerce_float(item)}
    raise TypeError(
        "Each energy state must be (label, energy), (label, energy, is_ts), "
        "a state dict, or an EnergyState instance"
    )


def _is_state_tuple(item: Any) -> bool:
    if isinstance(item, np.ndarray) and item.ndim == 1:
        item = item.tolist()
    return (
        isinstance(item, (tuple, list))
        and len(item) in (2, 3, 4)
        and (isinstance(item[0], (str, bytes)) or item[0] is None)
        and _is_scalar_or_missing(item[1])
    )


def _find_col(col_names: Sequence[str], candidates: Sequence[str]) -> str | None:
    lower_map: dict[str, str] = {}
    for col in col_names:
        lower_map.setdefault(col.lower(), col)
    return next((c for c in candidates if c in col_names), None) or next(
        (lower_map[c] for c in candidates if c in lower_map), None
    )


def _is_table_like(obj: Any) -> bool:
    return (
        _is_pandas_dataframe(obj)
        or _is_polars_dataframe(obj)
        or _is_pyarrow_table(obj)
        or _is_duckdb_relation(obj)
        or (
            not isinstance(obj, Mapping)
            and hasattr(obj, "columns")
            and hasattr(obj, "__getitem__")
        )
    )


def _is_columnar_mapping(obj: Mapping[str, Any]) -> bool:
    energy_col = _find_col([str(k) for k in obj], _ENERGY_COLS)
    if energy_col is None or not _is_1d_iterable(obj[energy_col]):
        return False
    vals = _sequence_values(obj[energy_col])
    if not all(_is_scalar_or_missing(v) for v in vals):
        return False
    if energy_col.lower() in ("energy", "energies"):
        return True
    n = len(vals)
    return all(
        _is_1d_iterable(v)
        and len(seq := _sequence_values(v)) == n
        and not any(isinstance(el, (Mapping, tuple, list)) for el in seq)
        for v in obj.values()
    )


def _normalize_table(
    obj: Any, *, default_name: str | None = None
) -> list[dict[str, Any]]:
    if _is_narwhals_object(obj) and (native := obj.to_native()) is not obj:
        return _normalize_table(native, default_name=default_name)
    if _is_duckdb_relation(obj):
        obj = obj.fetchnumpy()

    if isinstance(obj, Mapping):
        col_names = [str(k) for k in obj]
    elif _is_pyarrow_table(obj):
        col_names = list(obj.column_names)
    else:
        col_names = [str(c) for c in obj.columns]

    obj_any: Any = obj

    def _col(name: str) -> list[Any]:
        if _is_pyarrow_table(obj_any):
            return _sequence_values(obj_any.column(name))
        return _sequence_values(
            obj_any.get_column(name) if _is_polars_dataframe(obj_any) else obj_any[name]
        )

    energy_col = _find_col(col_names, _ENERGY_COLS)
    if energy_col is None:
        raise ValueError(
            "DataFrame or columnar mapping must include an energy column (e.g. 'energy', 'y', 'dg')"
        )
    energies = _col(energy_col)
    if not energies:
        return []

    def _opt(candidates: Sequence[str]) -> list[Any] | None:
        if (name := _find_col(col_names, candidates)) is None:
            return None
        vals = _col(name)
        if len(vals) != len(energies):
            raise ValueError(
                f"Column {name!r} length ({len(vals)}) does not match energy column ({len(energies)})"
            )
        return vals

    labels, positions, ts_flags, sublabels, colors, pathways = (
        _opt(_LABEL_COLS),
        _opt(_POS_COLS),
        _opt(_TS_COLS),
        _opt(_SUBLABEL_COLS),
        _opt(_COLOR_COLS),
        _opt(_PATHWAY_COLS),
    )

    grouped: dict[str, list[dict[str, Any]]] = {}
    for i, eng in enumerate(energies):
        st: dict[str, Any] = {
            "label": ""
            if (labels is None or _is_missing(labels[i]))
            else str(labels[i]),
            "energy": _coerce_float(eng),
        }
        if positions is not None and not _is_missing(positions[i]):
            st["position"] = _coerce_float(positions[i])
        if ts_flags is not None and not _is_missing(ts_flags[i]):
            st["is_transition_state"] = bool(ts_flags[i])
        if (
            sublabels is not None
            and not _is_missing(sublabels[i])
            and (sub := str(sublabels[i]).strip())
        ):
            st["sublabel"] = sub
        if colors is not None and not _is_missing(colors[i]):
            st["color"] = _coerce_single_color(colors[i])
        pw_name = (
            "" if (pathways is None or _is_missing(pathways[i])) else str(pathways[i])
        )
        grouped.setdefault(pw_name, []).append(st)

    pws: list[dict[str, Any]] = (
        [{"states": grouped[""]}]
        if pathways is None
        else [
            {"name": k, "states": v} if k else {"states": v} for k, v in grouped.items()
        ]
    )
    if len(pws) == 1 and default_name and not pws[0].get("name"):
        pws[0]["name"] = default_name
    return pws


def _normalize_pathway_dict(
    raw: Mapping[str, Any], default_name: str | None
) -> list[dict[str, Any]]:
    inner = _normalize_pathways(raw["states"], allow_multi=False)
    pw: dict[str, Any] = {"states": inner[0]["states"] if inner else []}
    eff_name = raw.get("name", default_name)
    if eff_name is not None and str(eff_name).strip():
        pw["name"] = str(eff_name)
    if raw.get("color") is not None:
        pw["color"] = _coerce_single_color(raw["color"])
    if (ls := raw.get("linestyle", raw.get("ls"))) is not None:
        pw["linestyle"] = str(ls)
    return [pw]


def _normalize_pathways(
    raw: Any, *, default_name: str | None = None, allow_multi: bool = True
) -> list[dict[str, Any]]:
    """Normalize tuples, dicts, EnergyPathway/EnergyState, NumPy arrays, or DataFrames."""
    if raw is None:
        return []
    if _is_narwhals_object(raw) and (native := raw.to_native()) is not raw:
        return _normalize_pathways(
            native, default_name=default_name, allow_multi=allow_multi
        )
    if _is_table_like(raw):
        return _normalize_table(raw, default_name=default_name)

    if isinstance(raw, EnergyPathway):
        pw: dict[str, Any] = {"states": [_normalize_state(s) for s in raw.states]}
        if eff_name := raw.name if raw.name is not None else default_name:
            pw["name"] = str(eff_name)
        if raw.color is not None:
            pw["color"] = _coerce_single_color(raw.color)
        if raw.linestyle:
            pw["linestyle"] = str(raw.linestyle)
        return [pw]

    if isinstance(raw, EnergyState):
        return [{"states": [_normalize_state(raw)]}]

    if isinstance(raw, Mapping):
        if not raw:
            return []
        keys = set(raw.keys())
        if (
            "states" in raw
            and keys.issubset(_PATHWAY_DICT_KEYS)
            and not _is_scalar_or_missing(raw["states"])
        ):
            return _normalize_pathway_dict(raw, default_name)
        if (
            allow_multi
            and any(k in raw for k in ("energy", "y", "value"))
            and keys.issubset(_STATE_DICT_KEYS)
            and _is_scalar_or_missing(_mapping_get(raw, "energy", "y", "value"))
        ):
            return [{"states": [_normalize_state(raw)]}]
        if _is_columnar_mapping(raw):
            return _normalize_table(raw, default_name=default_name)
        if all(_is_scalar_or_missing(v) for v in raw.values()):
            pw = {
                "states": [
                    {"label": str(k), "energy": _coerce_float(v)}
                    for k, v in raw.items()
                ]
            }
            if default_name:
                pw["name"] = default_name
            return [pw]
        if not allow_multi:
            raise ValueError(
                "Invalid nested pathway dict: expected 'states' key, columnar arrays, or {state_label: energy}"
            )
        if all(
            isinstance(v, Mapping)
            and "energy" in v
            and "states" not in v
            and _is_scalar_or_missing(v["energy"])
            for v in raw.values()
        ):
            states = []
            for k, v in raw.items():
                st = _normalize_state(v)
                st["label"] = st["label"] or str(k)
                states.append(st)
            return [{"states": states}]
        pws: list[dict[str, Any]] = []
        for pw_name, pw_val in raw.items():
            pws.extend(
                _normalize_pathways(
                    pw_val, default_name=str(pw_name), allow_multi=False
                )
            )
        return pws

    if isinstance(raw, np.ndarray):
        if raw.size == 0:
            return []
        if raw.ndim == 1 and (not allow_multi or raw.dtype != object):
            pw = {"states": [_normalize_state(v) for v in raw.tolist()]}
            if default_name:
                pw["name"] = default_name
            return [pw]
        if allow_multi and raw.ndim == 2:
            rows = raw.tolist()
            if rows and _is_state_tuple(rows[0]):
                return [{"states": [_normalize_state(r) for r in rows]}]
            return [{"states": [_normalize_state(v) for v in row]} for row in rows]

    if isinstance(raw, (str, bytes)):
        raise TypeError("states_or_pathways cannot be a bare string")

    items = _sequence_values(raw)
    if not items:
        return []
    first = items[0]
    is_multi = allow_multi and (
        isinstance(first, EnergyPathway)
        or (isinstance(first, Mapping) and "states" in first)
        or (
            not isinstance(first, (str, bytes, Mapping, EnergyState))
            and not _is_scalar_or_missing(first)
            and not _is_state_tuple(first)
            and _is_1d_iterable(first)
        )
    )
    if is_multi:
        pws = []
        for item in items:
            pws.extend(_normalize_pathways(item, allow_multi=False))
        return pws
    pw = {"states": [_normalize_state(item) for item in items]}
    if default_name:
        pw["name"] = default_name
    return [pw]
