"""Reaction coordinate and potential energy surface (PES) diagrams for Plotato.

Data-aware Python wrapper around Plotato's native Rust ``add_energy_diagram``
primitive so all backends render identical publication-grade profiles.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, TypeAlias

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
    mapping_get as _mapping_get,
    maybe_add_legend as _maybe_add_legend,
    unwrap_axes as _resolve_axes,
)

if TYPE_CHECKING:
    from ..axes import Axes

__all__ = [
    "ConnectorStyle",
    "EnergyBracket",
    "EnergyPathway",
    "EnergyState",
    "energy_diagram",
]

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
        return list(obj.to_pylist())
    if isinstance(obj, np.ndarray):
        return list(obj.tolist())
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

    def _col(name: str) -> list[Any]:
        if _is_pyarrow_table(obj):
            return _sequence_values(obj.column(name))
        return _sequence_values(
            obj.get_column(name) if _is_polars_dataframe(obj) else obj[name]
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

    pws = (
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


def _resolve_index(
    ref: int | str, pathways: list[dict[str, Any]], pathway_idx: int | None = None
) -> int:
    if isinstance(ref, (int, np.integer)) and not isinstance(ref, (bool, np.bool_)):
        return int(ref)
    if isinstance(ref, str):
        if pathway_idx is None:
            for idx, pw in enumerate(pathways):
                if pw.get("name") == ref:
                    return idx
            raise ValueError(f"Unknown pathway name {ref!r} in energy bracket")
        if not (0 <= pathway_idx < len(pathways)):
            raise ValueError(
                f"Bracket pathway index {pathway_idx} out of bounds for {len(pathways)} pathways"
            )
        for idx, st in enumerate(pathways[pathway_idx].get("states", [])):
            if st.get("label") == ref:
                return idx
        raise ValueError(f"State label {ref!r} not found in pathway {pathway_idx}")
    kind = "pathway" if pathway_idx is None else "state reference"
    raise TypeError(f"Bracket {kind} must be an int or str, got {type(ref).__name__}")


def _apply_smart_bracket_offsets(
    brackets: list[dict[str, Any]],
    explicit_flags: list[bool],
    pathways: list[dict[str, Any]],
    *,
    level_width: float,
    show_values: bool,
    show_labels: bool,
) -> None:
    """Nudge default-offset barrier arrows horizontally so they never slice through state text."""
    if (
        not brackets
        or not pathways
        or not (math.isfinite(level_width) and level_width > 0.0)
    ):
        return

    # Collect finite state geometry matching Rust's peak and text placement.
    states: list[tuple[int, int, float, float, bool, int]] = []
    by_key: dict[tuple[int, int], tuple[float, float, bool, int]] = {}
    for pw_idx, pw in enumerate(pathways):
        fin = [
            (
                st_idx,
                float(
                    st.get("position", st_idx)
                    if st.get("position") is not None
                    else st_idx
                ),
                float(st.get("energy", math.nan)),
                bool(st.get("is_transition_state", False)),
                max(len(str(st.get("label", ""))), len(str(st.get("sublabel", "")))),
            )
            for st_idx, st in enumerate(pw.get("states", []))
        ]
        fin = [row for row in fin if math.isfinite(row[1]) and math.isfinite(row[2])]
        for i, (st_idx, x, e, is_ts, llen) in enumerate(fin):
            is_peak = is_ts or (
                0 < i < len(fin) - 1 and e > fin[i - 1][2] and e > fin[i + 1][2]
            )
            states.append((pw_idx, st_idx, x, e, is_peak, llen))
            by_key[(pw_idx, st_idx)] = (x, e, is_peak, llen)
    if not states:
        return

    x_span = max(max(s[2] for s in states) - min(s[2] for s in states), 1.0)
    y_span = max(max(s[3] for s in states) - min(s[3] for s in states), 1.0)

    def _box(
        x: float, y: float, is_peak: bool, llen: int
    ) -> tuple[float, float, float, float]:
        above = (
            0.16 if (show_labels and is_peak) else (0.08 if show_values else 0.015)
        ) * y_span
        below = (0.12 if (show_labels and not is_peak) else 0.015) * y_span
        hw = max(
            0.50 * level_width, min(0.95 * level_width, 0.032 * max(llen, 3) * x_span)
        )
        return (x - hw, x + hw, y - below, y + above)

    used_shafts: list[tuple[float, float, float]] = []
    for br, is_explicit in zip(brackets, explicit_flags):
        pw_idx = int(br["pathway"])
        f_key, t_key = (pw_idx, int(br["from_state"])), (pw_idx, int(br["to_state"]))
        if f_key not in by_key or t_key not in by_key:
            continue
        fx, fy, f_peak, f_len = by_key[f_key]
        tx, ty, t_peak, t_len = by_key[t_key]
        y_lo, y_hi = (fy, ty) if fy <= ty else (ty, fy)

        if is_explicit:
            used_shafts.append((tx + float(br.get("x_offset", 0.0)), y_lo, y_hi))
            continue

        # Check collisions against intermediate/other states and endpoint text annotations.
        coll_hw = 0.0
        for s_pw, s_idx, sx, sy, s_peak, s_len in states:
            if (s_pw, s_idx) in (f_key, t_key):
                continue
            bx0, bx1, by0, by1 = _box(sx, sy, s_peak, s_len)
            if bx0 - 0.08 * level_width <= tx <= bx1 + 0.08 * level_width and min(
                y_hi, by1
            ) > max(y_lo, by0):
                coll_hw = max(coll_hw, 0.5 * (bx1 - bx0))

        for (ex, ey, e_peak, e_len), other_y in (
            ((tx, ty, t_peak, t_len), fy),
            *(
                (
                    [(fx, fy, f_peak, f_len), ty]
                    for _ in (0,)
                    if abs(fx - tx) < 0.5 * level_width
                )
            ),
        ):
            hits_above = other_y > ey and (show_values or (show_labels and e_peak))
            hits_below = other_y < ey and show_labels and not e_peak
            if hits_above or hits_below:
                _, bx1, _, _ = _box(ex, ey, e_peak, e_len)
                coll_hw = max(coll_hw, bx1 - ex)

        if coll_hw <= 0.0:
            used_shafts.append((tx, y_lo, y_hi))
            continue

        shift = max(0.72 * level_width, coll_hw + 0.12 * level_width)

        def _cost(dx: float) -> tuple[int, float]:
            cx = tx + dx
            hits = sum(
                1
                for s_pw, s_idx, sx, sy, s_peak, s_len in states
                if (s_pw, s_idx) not in (f_key, t_key)
                and (b := _box(sx, sy, s_peak, s_len))[0] <= cx <= b[1]
                and min(y_hi, b[3]) > max(y_lo, b[2])
            )
            hits += sum(
                1
                for ux, uy0, uy1 in used_shafts
                if abs(cx - ux) < 0.25 * level_width and min(y_hi, uy1) > max(y_lo, uy0)
            )
            return (hits, abs(dx) + (0.01 if dx < 0.0 else 0.0))

        best_dx = min((shift, -shift, 1.25 * shift, -1.25 * shift), key=_cost)
        br["x_offset"] = best_dx
        used_shafts.append((tx + best_dx, y_lo, y_hi))


def _normalize_brackets(
    brackets: Sequence[BracketInput] | None,
    pathways: list[dict[str, Any]],
    *,
    level_width: float,
    show_values: bool,
    show_labels: bool,
) -> list[dict[str, Any]] | None:
    if brackets is None:
        return None
    out: list[dict[str, Any]] = []
    explicit_flags: list[bool] = []

    for item in brackets:
        if isinstance(item, EnergyBracket):
            raw_from, raw_to, raw_pw, raw_lbl, raw_off = (
                item.from_state,
                item.to_state,
                item.pathway,
                item.label,
                item.x_offset,
            )
            include_off = True
        elif isinstance(item, Mapping):
            raw_from, raw_to = (
                _mapping_get(item, "from_state", "from"),
                _mapping_get(item, "to_state", "to"),
            )
            if raw_from is None or raw_to is None:
                raise ValueError(
                    "Bracket dict must contain 'from_state' and 'to_state'"
                )
            raw_pw, raw_lbl, raw_off = (
                item.get("pathway", 0),
                item.get("label"),
                item.get("x_offset"),
            )
            include_off = raw_off is not None
        elif isinstance(item, (tuple, list)) and len(item) in (2, 3, 4):
            raw_from, raw_to, raw_pw = item[0], item[1], 0
            raw_lbl = item[2] if len(item) >= 3 else None
            raw_off = item[3] if len(item) == 4 else None
            include_off = raw_off is not None
        else:
            raise TypeError(
                "Each bracket must be (from_state, to_state[, label[, x_offset]]), "
                "a bracket dict, or an EnergyBracket instance"
            )

        pw_idx = _resolve_index(raw_pw, pathways)
        br: dict[str, Any] = {
            "from_state": _resolve_index(raw_from, pathways, pw_idx),
            "to_state": _resolve_index(raw_to, pathways, pw_idx),
            "pathway": pw_idx,
        }
        if raw_lbl is not None:
            br["label"] = str(raw_lbl)
        if include_off:
            br["x_offset"] = float(raw_off)
        out.append(br)
        explicit_flags.append(include_off and float(raw_off) != 0.0)

    _apply_smart_bracket_offsets(
        out,
        explicit_flags,
        pathways,
        level_width=level_width,
        show_values=show_values,
        show_labels=show_labels,
    )
    return out


def _format_default_ylabel(
    energy_label: str, energy_symbol: str, units: str | None
) -> str:
    title = energy_label.strip() or "Energy"
    sym = energy_symbol.strip()
    unit = units.strip() if units is not None and units.strip() else None
    if sym and unit:
        return f"{title} (${sym}$, {unit})"
    if sym:
        return f"{title} (${sym}$)"
    return f"{title} ({unit})" if unit else title


def energy_diagram(
    ax: Axes,
    states_or_pathways: Any,
    *,
    connectors: ConnectorStyle = "dashed",
    brackets: Sequence[BracketInput] | None = None,
    ylabel: str | None = _DEFAULT_YLABEL,
    xlabel: str | None = None,
    title: str | None = None,
    color: Any = None,
    level_width: float = 0.42,
    level_linewidth: float = 3.2,
    connector_linewidth: float = 1.35,
    connector_alpha: float = 0.85,
    smooth_samples: int = 32,
    show_values: bool = True,
    show_labels: bool = True,
    value_decimals: int = 1,
    show_sign: bool = False,
    units: str | None = _DEFAULT_UNITS,
    energy_label: str = _DEFAULT_ENERGY_LABEL,
    energy_symbol: str = _DEFAULT_ENERGY_SYMBOL,
    label_fontsize: float = 8.5,
    value_fontsize: float = 8.0,
    bracket_fontsize: float = 8.0,
    bracket_color: Any = None,
    bracket_linewidth: float = 1.0,
    bracket_head_size: float = 5.5,
    show_zero_line: bool = False,
    show_transition_state_dagger: bool = True,
    show_legend: bool = True,
    clean_axes: bool = True,
    zorder: int | None = None,
    legend: Any = None,
    legend_kw: dict[str, Any] | None = None,
) -> Axes:
    r"""Plot a reaction coordinate or potential energy surface (PES) diagram on ``ax``.

    Renders horizontal energy-level bars for reactants, intermediates,
    transition states, and products linked by dashed, solid, or smooth
    cubic-Hermite PES connectors, with optional activation-barrier brackets
    and multi-pathway comparisons.

    Parameters
    ----------
    ax : Axes
        Target Plotato axes to render the energy profile onto.
    states_or_pathways : sequence, Mapping, EnergyPathway, ndarray, or DataFrame
        Reaction pathway specification accepted in any of these forms:

        1. Sequence of state specs for a single pathway: each state may be an
           :class:`EnergyState`, a ``(label, energy)``, ``(label, energy, is_ts)``,
           ``(label, energy, position)``, or ``(label, energy, is_ts, position)``
           tuple, a dict with ``'energy'`` (and optional ``'label'``,
           ``'position'``, ``'is_transition_state'``/``'ts'``, ``'sublabel'``,
           ``'color'``), or a bare numeric energy value.
        2. Sequence of :class:`EnergyPathway` objects, pathway dicts (with
           ``'states'``, optional ``'name'``, ``'color'``, ``'linestyle'``), or
           nested state sequences for multi-pathway comparisons.
        3. Mapping of ``{state_label: energy}`` for a single pathway, or
           ``{pathway_name: pathway_spec}`` for multiple named pathways.
        4. Columnar mapping or tabular DataFrame (pandas, Polars, PyArrow,
           DuckDB) containing an energy column (e.g. ``'energy'``, ``'dg'``)
           and optional ``'label'``, ``'position'``, ``'is_transition_state'``,
           ``'sublabel'``, ``'color'``, and ``'pathway'`` columns.
    connectors : {'dashed', 'solid', 'smooth', 'hermite', 'spline', 'cubic', 'pes', 'curve', '--', '-'}, default 'dashed'
        Style of segments linking consecutive stationary states.
    brackets : sequence of EnergyBracket, Mapping, or tuple, optional
        Vertical double-headed energy-difference brackets (e.g. activation
        barriers). Each entry may be an :class:`EnergyBracket`, a dict with
        ``'from_state'``/``'from'``, ``'to_state'``/``'to'``, optional
        ``'pathway'``, ``'label'``, and ``'x_offset'``, or a tuple
        ``(from_state, to_state[, label[, x_offset]])``.
    ylabel : str or None, default r"Free energy ($\Delta G$, kcal/mol)"
        Explicit y-axis label. Leave at the default to build the label
        automatically from ``energy_label``, ``energy_symbol``, and ``units``.
    xlabel : str or None, optional
        Explicit x-axis label. Defaults to ``"Reaction coordinate"``.
    title : str or None, optional
        Optional axes title string.
    color : str, tuple of float, sequence of colors, or None, optional
        Single color applied to all pathways (hex string, named color, or
        RGB/RGBA tuple) or a per-pathway sequence of colors. Defaults to the
        active Plotato color cycle.
    level_width : float, default 0.42
        Width of each horizontal stationary-state energy bar in
        reaction-coordinate units.
    level_linewidth : float, default 3.2
        Stroke width in points for horizontal stationary-state bars.
    connector_linewidth : float, default 1.35
        Stroke width in points for lines connecting consecutive states.
    connector_alpha : float, default 0.85
        Opacity in ``[0, 1]`` for inter-state connector segments.
    smooth_samples : int, default 32
        Number of interpolation samples per segment when ``connectors`` uses a
        smooth PES/Hermite curve style.
    show_values : bool, default True
        Whether to print numeric energy values beside each stationary state.
    show_labels : bool, default True
        Whether to display species/state text labels.
    value_decimals : int, default 1
        Decimal places used when formatting numeric energy values.
    show_sign : bool, default False
        When ``True``, prefix positive energy values with an explicit ``'+'``.
    units : str or None, default 'kcal/mol'
        Energy unit string displayed in the default y-axis label (e.g.
        ``'kcal/mol'``, ``'kJ/mol'``, ``'eV'``). Pass ``None`` to omit units.
    energy_label : str, default 'Free energy'
        Physical quantity name used in the automatic y-axis label.
    energy_symbol : str, default r'\Delta G'
        Math-mode symbol (without surrounding ``$``) used in the automatic
        y-axis label (e.g. ``r'\Delta G'``, ``r'\Delta H'``, ``'E'``).
    label_fontsize : float, default 8.5
        Font size in points for state labels.
    value_fontsize : float, default 8.0
        Font size in points for numeric energy annotations.
    bracket_fontsize : float, default 8.0
        Font size in points for energy-difference bracket labels.
    bracket_color : str, tuple of float, or None, optional
        Stroke and text color for barrier brackets (hex string, named color, or
        RGB/RGBA tuple). Defaults to the theme foreground color.
    bracket_linewidth : float, default 1.0
        Stroke width in points for vertical bracket shafts and leaders.
    bracket_head_size : float, default 5.5
        Arrowhead length in points for energy-difference brackets.
    show_zero_line : bool, default False
        Whether to draw a horizontal reference line at zero energy.
    show_transition_state_dagger : bool, default True
        When ``True``, append a transition-state double-dagger symbol to states
        flagged with ``is_transition_state=True``.
    show_legend : bool, default True
        Whether to display the pathway legend automatically when multiple named
        pathways are plotted.
    clean_axes : bool, default True
        When ``True``, hide numeric x-axis ticks and top/right spines for a
        clean chemistry-journal presentation.
    zorder : int or None, optional
        Base drawing order for the energy-diagram primitives.
    legend : bool, str, or None, optional
        Optional Plotato legend placement override (``True``, ``False``, or a
        location string such as ``'upper right'`` or ``'top'``).
    legend_kw : dict or None, optional
        Additional keyword arguments forwarded to the axes legend builder.

    Returns
    -------
    Axes
        The target :class:`Axes` instance with the reaction energy diagram added.

    Examples
    --------
    >>> import plotato as plt
    >>> from plotato.chem import EnergyPathway, EnergyState, energy_diagram
    >>> uncatalyzed = EnergyPathway(
    ...     name="Uncatalyzed",
    ...     color="#64748b",
    ...     states=[
    ...         EnergyState("Reactants", 0.0),
    ...         EnergyState("TS", 24.6, is_transition_state=True),
    ...         EnergyState("Products", -11.4),
    ...     ],
    ... )
    >>> catalyzed = EnergyPathway(
    ...     name="Pd-catalyzed",
    ...     color="#0f766e",
    ...     states=[
    ...         EnergyState("Reactants", 0.0, position=0.0),
    ...         EnergyState("TS1", 13.8, position=0.7, is_transition_state=True),
    ...         EnergyState("Int", -3.2, position=1.15),
    ...         EnergyState("TS2", 9.4, position=1.55, is_transition_state=True),
    ...         EnergyState("Products", -11.4, position=2.0),
    ...     ],
    ... )
    >>> fig, ax = plt.subplots(refwidth=4.6)
    >>> energy_diagram(
    ...     ax,
    ...     [uncatalyzed, catalyzed],
    ...     connectors="smooth",
    ...     brackets=[("Reactants", "TS", r"$\Delta G^\ddagger = 24.6$")],
    ...     units="kcal/mol",
    ...     title="Catalytic vs. Uncatalyzed Reaction Profile",
    ... )
    >>> fig.save("reaction_energy_diagram.svg")
    """
    handle, axes_id = _resolve_axes(ax, required_method="add_energy_diagram")

    pathways = _normalize_pathways(states_or_pathways)
    if color is not None and pathways:
        if _is_single_color_spec(color):
            coerced = _coerce_single_color(color)
            for pw in pathways:
                pw.setdefault("color", coerced)
        else:
            for pw, col in zip(pathways, list(color)):
                if col is not None:
                    pw.setdefault("color", _coerce_single_color(col))

    norm_brackets = _normalize_brackets(
        brackets,
        pathways,
        level_width=float(level_width),
        show_values=bool(show_values),
        show_labels=bool(show_labels),
    )

    if title is not None:
        ax.set_title(str(title))
    if xlabel is not None:
        ax.set_xlabel(str(xlabel))
    explicit_custom_ylabel = ylabel is not None and str(ylabel) != _DEFAULT_YLABEL
    if explicit_custom_ylabel:
        ax.set_ylabel(str(ylabel))

    handle.add_energy_diagram(
        axes_id,
        pathways,
        brackets=norm_brackets,
        connector_style=str(connectors),
        level_width=float(level_width),
        level_linewidth=float(level_linewidth),
        connector_linewidth=float(connector_linewidth),
        connector_alpha=float(connector_alpha),
        smooth_samples=int(smooth_samples),
        show_values=bool(show_values),
        show_labels=bool(show_labels),
        value_decimals=int(value_decimals),
        show_sign=bool(show_sign),
        units=str(units) if units is not None else None,
        energy_label=str(energy_label),
        energy_symbol=str(energy_symbol),
        label_fontsize=float(label_fontsize),
        value_fontsize=float(value_fontsize),
        bracket_fontsize=float(bracket_fontsize),
        bracket_color=_coerce_single_color(bracket_color),
        bracket_linewidth=float(bracket_linewidth),
        bracket_head_size=float(bracket_head_size),
        show_zero_line=bool(show_zero_line),
        show_transition_state_dagger=bool(show_transition_state_dagger),
        show_legend=bool(show_legend),
        clean_axes=bool(clean_axes),
        zorder=int(zorder) if zorder is not None else None,
    )

    if pathways and isinstance(fmt_meta := getattr(ax, "_format_meta", None), dict):
        if xlabel is None and not fmt_meta.get("xlabel"):
            fmt_meta["xlabel"] = "Reaction coordinate"
        if not explicit_custom_ylabel and not fmt_meta.get("ylabel"):
            fmt_meta["ylabel"] = _format_default_ylabel(
                str(energy_label),
                str(energy_symbol),
                str(units) if units is not None else None,
            )

    _maybe_add_legend(ax, legend, legend_kw)
    return ax
