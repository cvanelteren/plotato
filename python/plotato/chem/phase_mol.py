"""Phase-diagram tie-lines (lever rule) and 2D skeletal chemical structures for Plotato."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any, Literal, TypeAlias

import numpy as np

from ..data import _is_pandas_dataframe, _is_polars_dataframe, _to_numpy_1d
from ._common import (
    coerce_alpha as _coerce_alpha,
    coerce_float as _coerce_float,
    coerce_nonneg as _coerce_nonneg,
    coerce_nonneg_int as _coerce_nonneg_int,
    coerce_pos as _coerce_pos,
    df_to_rows as _df_to_rows,
    lower_key_map as _lower_key_map,
    normalize_color_str as _normalize_color,
    unwrap_axes as _resolve_axes,
    unwrap_container as _unwrap,
)

ColorLike: TypeAlias = (
    str | tuple[float, float, float] | tuple[float, float, float, float]
)
MoleculePreset: TypeAlias = Literal["benzene", "caffeine", "aspirin", "water"]
BoxCoords: TypeAlias = Literal["data", "axes"]

_MOLECULE_PRESETS = frozenset(
    {"benzene", "c6h6", "caffeine", "aspirin", "water", "h2o"}
)
_BINARY_KEYS: tuple[tuple[str, str], ...] = (
    ("x", "y"),
    ("x", "t"),
    ("x", "temperature"),
    ("comp", "t"),
    ("comp", "temp"),
    ("comp", "temperature"),
    ("composition", "temperature"),
    ("composition", "t"),
)
_TERNARY_KEYS: tuple[tuple[str, str, str], ...] = (
    ("t", "l", "r"),
    ("a", "b", "c"),
    ("top", "left", "right"),
    ("x1", "x2", "x3"),
)


def _cfloat(val: Any, name: str) -> float:
    return _coerce_float(val, name, unwrap=True)


def _is_scalar(obj: Any) -> bool:
    obj = _unwrap(obj)
    return (isinstance(obj, (int, float, np.number)) and not isinstance(obj, bool)) or (
        isinstance(obj, np.ndarray) and obj.ndim == 0
    )


def _is_nan(val: Any) -> bool:
    return isinstance(val, (float, np.floating)) and math.isnan(float(val))


def _match_keys(
    mapping: Mapping[str, Any], candidates: tuple[tuple[str, ...], ...]
) -> list[Any] | None:
    lmap = {str(k).strip().lower(): v for k, v in mapping.items()}
    return next(
        ([lmap[k] for k in g] for g in candidates if all(k in lmap for k in g)), None
    )


def _extract_point(
    obj: Any, dims: int, candidates: tuple[tuple[str, ...], ...], name: str
) -> tuple[float, ...]:
    obj = _unwrap(obj)
    if obj is None or isinstance(obj, (str, bytes, bool)):
        raise ValueError(f"{name} must be a {dims}-element coordinate, got {obj!r}")

    raw_vals: list[Any] | None = None
    if isinstance(obj, Mapping):
        if (matched := _match_keys(obj, candidates)) is not None:
            raw_vals = matched
        elif len(obj) == dims:
            raw_vals = list(obj.values())
        else:
            raise ValueError(
                f"{name} mapping must contain {dims} values or recognized coordinate keys, got keys {list(obj.keys())!r}"
            )
    elif _is_pandas_dataframe(obj) or _is_polars_dataframe(obj):
        is_pl = _is_polars_dataframe(obj)
        nrows = int(obj.height) if is_pl else len(obj)
        if nrows != 1:
            raise ValueError(f"{name} DataFrame must have exactly 1 row, got {nrows}")
        cols = [str(c) for c in obj.columns]
        l2c = {c.strip().lower(): c for c in cols}
        sel = next(
            ([l2c[k] for k in g] for g in candidates if all(k in l2c for k in g)), None
        )
        if sel is None:
            if len(cols) != dims:
                raise ValueError(
                    f"{name} DataFrame must have {dims} columns or matching coordinate names, got {cols!r}"
                )
            sel = cols
        raw_vals = [obj.get_column(c)[0] if is_pl else obj[c].iloc[0] for c in sel]
    elif (
        hasattr(obj, "index")
        and hasattr(obj, "to_dict")
        and not isinstance(obj, np.ndarray)
    ):
        if isinstance(as_dict := obj.to_dict(), Mapping):
            raw_vals = _match_keys(as_dict, candidates)

    if raw_vals is None:
        arr = _to_numpy_1d(obj)
        if arr.size != dims:
            raise ValueError(f"{name} must have length {dims}, got {arr.size}")
        raw_vals = arr.tolist()

    return tuple(_cfloat(v, f"{name}[{i}]") for i, v in enumerate(raw_vals))


def _looks_like_len3(obj: Any) -> bool:
    obj = _unwrap(obj)
    if obj is None or isinstance(obj, (str, bytes, bool)) or _is_scalar(obj):
        return False
    if isinstance(obj, Mapping):
        return _match_keys(obj, _TERNARY_KEYS) is not None or len(obj) == 3
    if _is_pandas_dataframe(obj) or _is_polars_dataframe(obj):
        return (
            int(obj.height) if _is_polars_dataframe(obj) else len(obj)
        ) == 1 and len(obj.columns) == 3
    try:
        return _to_numpy_1d(obj).size == 3
    except (TypeError, ValueError):
        return False


def _extract_binary_x0(x0: Any, expected_temp: float) -> float:
    if _is_scalar(x0):
        return _cfloat(x0, "x0")
    x0_u = _unwrap(x0)
    pair: list[Any] | None = None
    if isinstance(x0_u, Mapping):
        if (matched := _match_keys(x0_u, _BINARY_KEYS)) is not None:
            pair = matched
        elif len(x0_u) == 1:
            return _cfloat(next(iter(x0_u.values())), "x0")
    if pair is None:
        arr = _to_numpy_1d(x0_u)
        if arr.size == 1:
            return _cfloat(arr.item(), "x0")
        if arr.size != 2:
            raise ValueError(
                f"Binary tie-line x0 must be a scalar composition or (x0, temperature) pair, got size {arr.size}"
            )
        pair = [arr[0], arr[1]]
    xv, tv = _cfloat(pair[0], "x0[0]"), _cfloat(pair[1], "x0[1]")
    if not math.isclose(tv, expected_temp, rel_tol=1e-6, abs_tol=1e-9):
        raise ValueError(
            f"Binary tie-line overall composition temperature ({tv}) does not match tie-line temperature ({expected_temp})"
        )
    return xv


def tie_line(
    ax: Any,
    p1: Any,
    p2: Any,
    x0: Any = None,
    *,
    ternary: bool = False,
    lever_labels: bool = True,
    temperature: float | None = None,
    color: ColorLike | None = None,
    linewidth: float = 1.8,
    linestyle: str = "-",
    alpha: float = 0.95,
    label: str | None = None,
    show_endpoints: bool = True,
    show_overall: bool = True,
    overall_color: ColorLike | None = None,
    marker_size: float = 42.0,
    show_brackets: bool | None = None,
    bracket_color: ColorLike | None = None,
    bracket_offset: float = 0.06,
    bracket_tick_height: float = 0.024,
    drop_y: float | None = None,
    alpha_phase_name: str = r"\alpha",
    beta_phase_name: str = r"\beta",
    overall_label: str | None = None,
    percent_decimals: int = 1,
    font_size: float = 8.5,
    ternary_scale: float | None = None,
    zorder: int | None = None,
    lw: float | None = None,
    ls: str | None = None,
    fontsize: float | None = None,
) -> dict[str, Any]:
    r"""Draw a binary isothermal or ternary phase-diagram tie-line and compute lever-rule fractions.

    Draws a phase-equilibrium tie-line between two coexisting phase boundary
    endpoints ``p1`` (alpha phase) and ``p2`` (beta phase), optionally marks an
    overall bulk composition ``x0``, annotates lever-rule arm brackets, and
    returns the exact mass/mole phase fractions ``f_alpha`` and ``f_beta``.

    Parameters
    ----------
    ax : Axes
        Target Plotato :class:`Axes` instance (standard binary T-x phase axes
        or ternary simplex axes created with ``projection='ternary'``).
    p1 : float, sequence, Mapping, or 1-row DataFrame
        First tie-line endpoint (alpha phase). In binary mode: a 2-element
        ``(composition, temperature)`` tuple/array, a dict with keys such as
        ``('x', 't')`` or ``('composition', 'temperature')``, a 1-row
        DataFrame, or a scalar composition when ``temperature`` is supplied.
        In ternary mode: a 3-element barycentric coordinate ``(t, l, r)``, a
        dict with keys ``('t', 'l', 'r')``/``('a', 'b', 'c')``/``('x1', 'x2', 'x3')``,
        or a 1-row 3-column DataFrame.
    p2 : float, sequence, Mapping, or 1-row DataFrame
        Second tie-line endpoint (beta phase), accepting the same binary or
        ternary coordinate formats as ``p1``. In binary mode its temperature
        must match ``p1``.
    x0 : float, sequence, Mapping, or None, optional
        Overall bulk composition along the tie-line at which to evaluate the
        lever rule. In binary mode: a scalar composition or ``(x0, temperature)``
        pair/dict. In ternary mode: a 3-element barycentric point ``(t, l, r)``.
        When ``None``, only the tie-line segment and endpoints are drawn and
        lever-rule return fields are ``None``.
    ternary : bool, default False
        Force ternary barycentric mode. Automatically enabled when ``ax`` is a
        ternary axes and both ``p1`` and ``p2`` are 3-component coordinates.
    lever_labels : bool, default True
        Whether to draw lever-rule arm brackets and percentage labels when
        ``x0`` is supplied.
    temperature : float or None, optional
        Isothermal tie-line temperature (e.g. K or degC) in binary mode.
        Required when ``p1`` and ``p2`` are passed as scalar compositions.
    color : str or tuple of float, optional
        Tie-line segment and endpoint marker color.
    linewidth : float, default 1.8
        Tie-line stroke width in points.
    linestyle : str, default '-'
        Tie-line stroke dash pattern (e.g. ``'-'``, ``'--'``, ``':'``).
    alpha : float, default 0.95
        Tie-line and marker opacity in ``[0, 1]``.
    label : str or None, optional
        Legend label for the tie-line.
    show_endpoints : bool, default True
        Whether to plot circular markers at the ``p1`` and ``p2`` phase
        boundary endpoints.
    show_overall : bool, default True
        Whether to plot a distinct marker at the overall bulk composition ``x0``.
    overall_color : str or tuple of float, optional
        Marker color for the bulk composition point ``x0``.
    marker_size : float, default 42.0
        Endpoint and bulk-composition marker area in points^2.
    show_brackets : bool or None, optional
        Explicit override for ``lever_labels`` controlling lever-arm brackets.
    bracket_color : str or tuple of float, optional
        Stroke and label color for lever-rule brackets.
    bracket_offset : float, default 0.06
        Perpendicular offset of the lever-rule brackets from the tie-line in
        data/simplex units.
    bracket_tick_height : float, default 0.024
        End-tick height for the lever-rule dimension brackets.
    drop_y : float or None, optional
        Optional vertical baseline y-value to which dashed drop-lines descend
        from ``p1``, ``x0``, and ``p2`` in binary T-x diagrams.
    alpha_phase_name : str, default r'\alpha'
        Math-mode or plain name for the phase at ``p1`` (used in bracket text).
    beta_phase_name : str, default r'\beta'
        Math-mode or plain name for the phase at ``p2`` (used in bracket text).
    overall_label : str or None, optional
        Optional annotation text placed next to the overall composition ``x0``.
    percent_decimals : int, default 1
        Decimal places shown for phase fraction percentages in bracket labels.
    font_size : float, default 8.5
        Font size in points for lever-rule labels.
    ternary_scale : float or None, optional
        Total simplex sum (e.g. ``1.0`` or ``100.0``) used in ternary mode.
        Defaults to the axes' configured ternary scale.
    zorder : int or None, optional
        Drawing order for the tie-line and brackets.
    lw : float or None, optional
        Short alias for ``linewidth``; takes precedence when provided.
    ls : str or None, optional
        Short alias for ``linestyle``; takes precedence when provided.
    fontsize : float or None, optional
        Short alias for ``font_size``; takes precedence when provided.

    Returns
    -------
    dict of str to Any
        Dictionary with lever-rule results including ``'f_alpha'``,
        ``'f_beta'``, ``'on_segment'``, ``'off_line_distance'``,
        ``'overall_xy'``, and endpoint coordinates. When ``x0`` is ``None``,
        the lever-rule entries are ``None``.

    Raises
    ------
    ValueError
        If binary endpoint temperatures conflict, if ``temperature`` is omitted
        for scalar binary endpoints, or if coordinates have invalid dimensions.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> from plotato.chem import tie_line
    >>> x_b = np.linspace(0.0, 1.0, 120)
    >>> t_liq = 1085.0 + 370.0 * x_b + 85.0 * x_b * (1.0 - x_b)
    >>> t_sol = 1085.0 + 370.0 * x_b - 135.0 * x_b * (1.0 - x_b)
    >>> fig, ax = plt.subplots(refwidth=4.2)
    >>> ax.plot(x_b, t_liq, color="#1d4ed8", label="Liquidus")
    >>> ax.plot(x_b, t_sol, color="#dc2626", label="Solidus")
    >>> res = tie_line(
    ...     ax,
    ...     (0.32, 1250.0),
    ...     (0.66, 1250.0),
    ...     x0=0.45,
    ...     alpha_phase_name="L",
    ...     beta_phase_name=r"\alpha",
    ...     drop_y=1085.0,
    ... )
    >>> ax.format(
    ...     xlabel="Mole fraction Ni ($x_{\\mathrm{Ni}}$)",
    ...     ylabel="Temperature ($T$, °C)",
    ...     title="Cu-Ni Binary Isomorphous Tie-Line",
    ... )
    >>> fig.save("cuni_tie_line.svg")
    """
    handle, axes_id = _resolve_axes(ax)
    use_ternary = bool(ternary) or (
        bool(getattr(ax, "_is_ternary", False))
        and _looks_like_len3(p1)
        and _looks_like_len3(p2)
    )

    eff_scale: float | None = None
    if ternary_scale is not None:
        eff_scale = _coerce_pos(ternary_scale, "ternary_scale", unwrap=True)
    elif (
        use_ternary
        and (cfg_scale := getattr(ax, "_ternary_cfg", {}).get("scale")) is not None
    ):
        eff_scale = _cfloat(cfg_scale, "ternary_scale")

    has_x0 = x0 is not None
    raw_brackets = lever_labels if show_brackets is None else show_brackets
    shared_kw: dict[str, Any] = {
        "color": _normalize_color(color),
        "linewidth": _coerce_nonneg(
            lw if lw is not None else linewidth, "linewidth", unwrap=True
        ),
        "linestyle": str(ls if ls is not None else linestyle),
        "alpha": _coerce_alpha(alpha, unwrap=True),
        "label": label,
        "show_endpoints": bool(show_endpoints),
        "show_overall": bool(show_overall) if has_x0 else False,
        "overall_color": _normalize_color(overall_color),
        "marker_size": _coerce_pos(marker_size, "marker_size", unwrap=True),
        "show_brackets": bool(raw_brackets) if has_x0 else False,
        "bracket_color": _normalize_color(bracket_color),
        "bracket_offset": _cfloat(bracket_offset, "bracket_offset"),
        "bracket_tick_height": _cfloat(bracket_tick_height, "bracket_tick_height"),
        "drop_y": _cfloat(drop_y, "drop_y") if drop_y is not None else None,
        "alpha_phase_name": str(alpha_phase_name),
        "beta_phase_name": str(beta_phase_name),
        "overall_label": overall_label if has_x0 else None,
        "percent_decimals": _coerce_nonneg_int(percent_decimals, "percent_decimals"),
        "font_size": _coerce_pos(
            fontsize if fontsize is not None else font_size, "font_size", unwrap=True
        ),
        "ternary_scale": eff_scale,
        "zorder": int(zorder) if zorder is not None else None,
    }

    if use_ternary:
        a_comp = _extract_point(p1, 3, _TERNARY_KEYS, "p1")
        b_comp = _extract_point(p2, 3, _TERNARY_KEYS, "p2")
        o_comp = (
            _extract_point(x0, 3, _TERNARY_KEYS, "x0")
            if has_x0
            else tuple(0.5 * (a + b) for a, b in zip(a_comp, b_comp))
        )
        res: dict[str, Any] = handle.add_ternary_tie_line(
            axes_id, a_comp, b_comp, o_comp, **shared_kw
        )
    else:
        if _is_scalar(p1) and _is_scalar(p2):
            if temperature is None:
                raise ValueError(
                    "temperature must be provided when p1 and p2 are passed as scalar compositions"
                )
            x_a, x_b, temp = (
                _cfloat(p1, "p1"),
                _cfloat(p2, "p2"),
                _cfloat(temperature, "temperature"),
            )
        else:
            x_a, t1 = _extract_point(p1, 2, _BINARY_KEYS, "p1")
            x_b, t2 = _extract_point(p2, 2, _BINARY_KEYS, "p2")
            if not math.isclose(t1, t2, rel_tol=1e-6, abs_tol=1e-9):
                raise ValueError(
                    f"Binary isothermal tie-line endpoints must share the same temperature, got p1[1]={t1} and p2[1]={t2}"
                )
            temp = 0.5 * (t1 + t2)
            if temperature is not None:
                t_arg = _cfloat(temperature, "temperature")
                if not math.isclose(temp, t_arg, rel_tol=1e-6, abs_tol=1e-9):
                    raise ValueError(
                        f"temperature={t_arg} conflicts with endpoint temperatures ({temp})"
                    )
                temp = t_arg
        x0_val = _extract_binary_x0(x0, temp) if has_x0 else 0.5 * (x_a + x_b)
        res = handle.add_tie_line(axes_id, x_a, x_b, temp, x0_val, **shared_kw)

    if not has_x0:
        for k in ("f_alpha", "f_beta", "on_segment", "off_line_distance", "overall_xy"):
            res[k] = None
    return res


def _col_map_to_rows(mapping: Mapping[str, Any], name: str) -> list[dict[str, Any]]:
    cols: dict[str, list[Any]] = {}
    length: int | None = None
    for k, v in mapping.items():
        arr = _to_numpy_1d(v).tolist()
        if length is None:
            length = len(arr)
        elif len(arr) != length:
            raise ValueError(
                f"{name} column {k!r} has length {len(arr)}, expected {length}"
            )
        cols[str(k)] = arr
    return [{k: cols[k][i] for k in cols} for i in range(length or 0)]


def _normalize_atom_dict(raw: Mapping[str, Any], idx: int) -> dict[str, Any]:
    lmap = _lower_key_map(raw)
    elem_key = next(
        (lmap[k] for k in ("element", "symbol", "el", "atom") if k in lmap), None
    )
    if elem_key is None:
        raise ValueError(
            f"atom dict at index {idx} must contain 'element' (or 'symbol')"
        )
    if "x" not in lmap or "y" not in lmap:
        raise ValueError(f"atom dict at index {idx} must contain 'x' and 'y'")
    if not (elem := str(raw[elem_key]).strip()):
        raise ValueError(f"atom at index {idx} has an empty element symbol")

    out: dict[str, Any] = {
        "element": elem,
        "x": _cfloat(raw[lmap["x"]], f"atoms[{idx}].x"),
        "y": _cfloat(raw[lmap["y"]], f"atoms[{idx}].y"),
    }
    if "label" in lmap and (lbl := raw[lmap["label"]]) is not None and not _is_nan(lbl):
        out["label"] = str(lbl)
    if (
        "charge" in lmap
        and raw[lmap["charge"]] is not None
        and not _is_nan(ch := _unwrap(raw[lmap["charge"]]))
    ):
        if isinstance(ch, bool):
            raise TypeError(f"atoms[{idx}].charge must be an integer, got bool")
        out["charge"] = (
            round(float(ch)) if isinstance(ch, (float, np.floating)) else int(ch)
        )
    h_key = next(
        (lmap[k] for k in ("explicit_hydrogens", "hydrogens", "h") if k in lmap), None
    )
    if (
        h_key is not None
        and raw[h_key] is not None
        and not _is_nan(hv := _unwrap(raw[h_key]))
    ):
        out["explicit_hydrogens"] = _coerce_nonneg_int(
            hv, f"atoms[{idx}].explicit_hydrogens"
        )
    if (
        "show_label" in lmap
        and raw[lmap["show_label"]] is not None
        and not _is_nan(sv := _unwrap(raw[lmap["show_label"]]))
    ):
        out["show_label"] = bool(sv)
    return out


def _normalize_bond_order(order: Any, idx: int) -> str | int:
    order = _unwrap(order)
    if isinstance(order, bool):
        raise TypeError(f"bonds[{idx}].order cannot be a bool")
    if isinstance(order, str):
        return order.strip()
    if isinstance(order, (int, np.integer)):
        if (iv := int(order)) in (1, 2, 3):
            return iv
        raise ValueError(
            f"bonds[{idx}] numeric order must be 1, 2, 3, or 1.5, got {iv}"
        )
    if isinstance(order, (float, np.floating)):
        fv = float(order)
        if not math.isfinite(fv):
            raise ValueError(f"bonds[{idx}].order must be finite, got {fv}")
        if math.isclose(fv, 1.5, abs_tol=1e-9):
            return "aromatic"
        if fv.is_integer() and int(fv) in (1, 2, 3):
            return int(fv)
        raise ValueError(
            f"bonds[{idx}] numeric order must be 1, 2, 3, or 1.5, got {fv}"
        )
    raise TypeError(
        f"bonds[{idx}].order must be a str, int, or float, got {type(order).__name__}"
    )


def _normalize_bond_dict(raw: Mapping[str, Any], idx: int) -> dict[str, Any]:
    lmap = _lower_key_map(raw)
    fk = next((lmap[k] for k in ("from", "src", "i", "a") if k in lmap), None)
    tk = next((lmap[k] for k in ("to", "dst", "j", "b") if k in lmap), None)
    if fk is None or tk is None:
        raise ValueError(
            f"bond dict at index {idx} must contain 'from' and 'to' atom indices"
        )
    out: dict[str, Any] = {
        "from": _coerce_nonneg_int(raw[fk], f"bonds[{idx}].from"),
        "to": _coerce_nonneg_int(raw[tk], f"bonds[{idx}].to"),
    }
    ok = next((lmap[k] for k in ("order", "type", "kind") if k in lmap), None)
    if ok is not None and raw[ok] is not None and not _is_nan(raw[ok]):
        norm_ord = _normalize_bond_order(raw[ok], idx)
        out["order"] = (
            norm_ord
            if isinstance(norm_ord, str)
            else {1: "single", 2: "double", 3: "triple"}[norm_ord]
        )
    return out


def _as_list(obj: Any, name: str) -> list[Any]:
    if isinstance(obj, (str, bytes)):
        raise TypeError(f"{name} must be a sequence or table, got {type(obj).__name__}")
    try:
        return list(obj)
    except TypeError as exc:
        raise TypeError(
            f"{name} must be a sequence or table, got {type(obj).__name__}"
        ) from exc


def _normalize_atoms(atoms: Any) -> list[dict[str, Any] | tuple[str, float, float]]:
    atoms = _unwrap(atoms)
    if atoms is None:
        raise ValueError("atoms cannot be None when not using a molecule preset")
    if _is_pandas_dataframe(atoms) or _is_polars_dataframe(atoms):
        return [_normalize_atom_dict(r, i) for i, r in enumerate(_df_to_rows(atoms))]
    if isinstance(atoms, Mapping):
        return [
            _normalize_atom_dict(r, i)
            for i, r in enumerate(_col_map_to_rows(atoms, "atoms"))
        ]

    parsed: list[dict[str, Any] | tuple[str, float, float]] = []
    for i, item in enumerate(_as_list(atoms, "atoms")):
        item = _unwrap(item)
        if isinstance(item, Mapping):
            parsed.append(_normalize_atom_dict(item, i))
            continue
        if isinstance(item, np.ndarray):
            item = item.tolist()
        if isinstance(item, (tuple, list)) and len(item) == 3:
            if not (elem := str(item[0]).strip()):
                raise ValueError(f"atom at index {i} has an empty element symbol")
            parsed.append(
                (
                    elem,
                    _cfloat(item[1], f"atoms[{i}][1]"),
                    _cfloat(item[2], f"atoms[{i}][2]"),
                )
            )
        elif (
            isinstance(item, (tuple, list))
            and len(item) == 4
            and isinstance(item[3], Mapping)
        ):
            merged = {"element": item[0], "x": item[1], "y": item[2], **dict(item[3])}
            parsed.append(_normalize_atom_dict(merged, i))
        else:
            raise ValueError(
                f"invalid atom at index {i}: expected (element, x, y) tuple or atom dict"
            )
    return parsed


def _normalize_bonds(bonds: Any) -> list[Any] | None:
    bonds = _unwrap(bonds)
    if bonds is None:
        return None
    if _is_pandas_dataframe(bonds) or _is_polars_dataframe(bonds):
        return [_normalize_bond_dict(r, i) for i, r in enumerate(_df_to_rows(bonds))]
    if isinstance(bonds, Mapping):
        return [
            _normalize_bond_dict(r, i)
            for i, r in enumerate(_col_map_to_rows(bonds, "bonds"))
        ]
    if isinstance(bonds, np.ndarray):
        if bonds.size == 0:
            return []
        if bonds.ndim != 2 or bonds.shape[1] not in (2, 3):
            raise ValueError(
                f"bonds ndarray must have shape (M, 2) or (M, 3), got {bonds.shape}"
            )
        return [
            (
                _coerce_nonneg_int(r[0], f"bonds[{i}, 0]"),
                _coerce_nonneg_int(r[1], f"bonds[{i}, 1]"),
            )
            if bonds.shape[1] == 2
            else (
                _coerce_nonneg_int(r[0], f"bonds[{i}, 0]"),
                _coerce_nonneg_int(r[1], f"bonds[{i}, 1]"),
                _normalize_bond_order(r[2], i),
            )
            for i, r in enumerate(bonds)
        ]

    parsed: list[Any] = []
    for i, item in enumerate(_as_list(bonds, "bonds")):
        item = _unwrap(item)
        if isinstance(item, Mapping):
            parsed.append(_normalize_bond_dict(item, i))
            continue
        if isinstance(item, np.ndarray):
            item = item.tolist()
        if isinstance(item, (tuple, list)) and len(item) in (2, 3):
            u, v = (
                _coerce_nonneg_int(item[0], f"bonds[{i}][0]"),
                _coerce_nonneg_int(item[1], f"bonds[{i}][1]"),
            )
            parsed.append(
                (u, v) if len(item) == 2 else (u, v, _normalize_bond_order(item[2], i))
            )
        else:
            raise ValueError(
                f"invalid bond at index {i}: expected (from, to[, order]) tuple or bond dict"
            )
    return parsed


def _make_box_placement(
    bx: float, by: float, bw: float, bh: float, coords: BoxCoords, label: str
) -> Any:
    if bw <= 0.0 or bh <= 0.0:
        raise ValueError(f"{label} width and height must be > 0, got ({bw}, {bh})")
    if coords == "axes":
        return ("axes_inset", [bx, by, bw, bh])
    if coords == "data":
        return ("data_box", bx, by, bw, bh)
    raise ValueError(f"box_coords must be 'data' or 'axes', got {coords!r}")


def _resolve_molecule_placement(
    box: Any, inset: Any, box_coords: BoxCoords, placement: Any
) -> Any:
    if sum(x is not None for x in (box, inset, placement)) > 1:
        raise ValueError("Specify at most one of 'box', 'inset', or 'placement'")
    if inset is not None:
        return _make_box_placement(
            *_extract_point(inset, 4, (), "inset"), "axes", "inset"
        )
    if box is None:
        return placement
    box_u = _unwrap(box)
    if isinstance(box_u, Mapping):
        if "kind" in box_u:
            return dict(box_u)
        if "bounds_frac" in box_u or "bounds" in box_u:
            b = box_u.get("bounds_frac", box_u.get("bounds"))
            return _make_box_placement(
                *_extract_point(b, 4, (), "box['bounds_frac']"), "axes", "box"
            )
        lmap = _lower_key_map(box_u)
        wk = next((lmap[k] for k in ("width", "w") if k in lmap), None)
        hk = next((lmap[k] for k in ("height", "h") if k in lmap), None)
        if "x" in lmap and "y" in lmap and wk and hk:
            return _make_box_placement(
                _cfloat(box_u[lmap["x"]], "box['x']"),
                _cfloat(box_u[lmap["y"]], "box['y']"),
                _cfloat(box_u[wk], "box['width']"),
                _cfloat(box_u[hk], "box['height']"),
                box_coords,
                "box",
            )
        raise ValueError(
            "box mapping must contain ('x', 'y', 'width', 'height') or 'bounds_frac'"
        )
    return _make_box_placement(*_extract_point(box_u, 4, (), "box"), box_coords, "box")


def molecule2d(
    ax: Any,
    atoms_or_preset: MoleculePreset | str | Sequence[Any] | Mapping[str, Any] | Any,
    bonds: Sequence[Any] | Mapping[str, Any] | np.ndarray | Any | None = None,
    *,
    box: tuple[float, float, float, float]
    | Sequence[float]
    | Mapping[str, Any]
    | None = None,
    inset: tuple[float, float, float, float] | Sequence[float] | None = None,
    box_coords: BoxCoords = "data",
    placement: Any = None,
    name: str | None = None,
    formula: str | None = None,
    bond_color: ColorLike | None = None,
    bond_width: float = 1.6,
    bond_offset: float = 0.15,
    wedge_half_width: float = 0.11,
    dash_count: int = 6,
    label_trim: float = 0.24,
    font_size: float = 10.0,
    halo_color: ColorLike | None = None,
    halo_width: float = 2.8,
    show_terminal_carbons: bool = True,
    show_all_carbons: bool = False,
    cpk_coloring: bool = True,
    color_bonds_by_atom: bool = False,
    show_title: bool = False,
    box_facecolor: ColorLike | None = None,
    box_edgecolor: ColorLike | None = None,
    box_edgewidth: float = 0.9,
    padding: float = 0.16,
    scale: float = 1.0,
    offset: tuple[float, float] = (0.0, 0.0),
    auto_configure_axes: bool = True,
    alpha: float = 1.0,
    zorder: int | None = None,
    fontsize: float | None = None,
) -> Any:
    r"""Draw a 2D skeletal chemical structure onto ``ax`` using Plotato's pure-Rust renderer.

    Renders standalone or inset 2D skeletal molecular diagrams with CPK
    heteroatom coloring, double/triple/aromatic bonds, stereochemical wedges
    and hashed dashes, and optional framing boxes directly on any Plotato axes.

    Parameters
    ----------
    ax : Axes
        Target Plotato :class:`Axes` instance (standalone molecule canvas or
        existing spectrum/reaction axes when using ``box`` or ``inset``).
    atoms_or_preset : str, sequence, Mapping, or DataFrame
        Either a built-in molecule preset name (``'benzene'``/``'c6h6'``,
        ``'caffeine'``, ``'aspirin'``, or ``'water'``/``'h2o'``), a molecule
        dict with keys ``'atoms'`` and optional ``'bonds'``, ``'name'``,
        ``'formula'``, or an atom list/table where each atom is a
        ``(element, x, y)`` tuple, a ``(element, x, y, attrs_dict)`` tuple, a
        dict with ``'element'``/``'symbol'``, ``'x'``, ``'y'`` (plus optional
        ``'label'``, ``'charge'``, ``'explicit_hydrogens'``, ``'show_label'``),
        a columnar mapping, or a pandas/Polars DataFrame.
    bonds : sequence, Mapping, ndarray, DataFrame, or None, optional
        Bond connectivity specifications (must be omitted when using a named
        preset). Accepts a sequence of ``(from_idx, to_idx)`` or
        ``(from_idx, to_idx, order)`` tuples, an ``(M, 2)`` or ``(M, 3)``
        NumPy array, dicts with ``'from'``/``'src'``/``'i'``,
        ``'to'``/``'dst'``/``'j'``, and optional ``'order'``/``'type'`` (``1``,
        ``2``, ``3``, ``1.5``, ``'single'``, ``'double'``, ``'triple'``,
        ``'aromatic'``, ``'wedge'``, ``'dash'``), or a DataFrame.
    box : tuple of 4 floats, Mapping, or None, optional
        Bounding box ``(x, y, width, height)`` or dict with
        ``('x', 'y', 'width', 'height')`` or ``'bounds_frac'`` placing the
        molecule inside an existing plot in ``box_coords`` coordinates.
        Mutually exclusive with ``inset`` and ``placement``.
    inset : tuple of 4 floats or None, optional
        Shortcut for an axes-fraction inset box ``(x0, y0, width, height)``
        with coordinates in ``[0, 1]`` (e.g. ``(0.55, 0.55, 0.40, 0.40)``).
        Mutually exclusive with ``box`` and ``placement``.
    box_coords : {'data', 'axes'}, default 'data'
        Coordinate system interpreting ``box``: ``'data'`` uses axes data
        coordinates; ``'axes'`` uses normalized axes fraction ``[0, 1]``.
    placement : tuple, Mapping, or None, optional
        Low-level native placement descriptor passed directly to the Rust
        renderer (such as ``('axes_inset', [x, y, w, h])``,
        ``('data_box', x, y, w, h)``, or a ``{'kind': ...}`` dict). Mutually
        exclusive with ``box`` and ``inset``.
    name : str or None, optional
        Molecule title displayed when ``show_title=True``.
    formula : str or None, optional
        Optional molecular formula string (e.g. ``"C8H10N4O2"``) shown alongside
        or below the title.
    bond_color : str or tuple of float, optional
        Default bond stroke color (hex string, named color, or RGB/RGBA tuple).
    bond_width : float, default 1.6
        Bond stroke width in points.
    bond_offset : float, default 0.15
        Parallel spacing between multiple-bond lines in molecular coordinate
        units.
    wedge_half_width : float, default 0.11
        Half-width of the wide end of stereochemical wedged/dashed bonds in
        molecular coordinate units.
    dash_count : int, default 6
        Number of hash bars drawn for stereochemical dashed bonds (must be >= 1).
    label_trim : float, default 0.24
        Fractional shortening of bonds near labeled atom symbols so strokes do
        not collide with text.
    font_size : float, default 10.0
        Font size in points for atom element symbols and charges.
    halo_color : str or tuple of float, optional
        Background halo stroke color behind atom labels for legibility over
        spectra or gridlines.
    halo_width : float, default 2.8
        Halo stroke width in points around atom labels.
    show_terminal_carbons : bool, default True
        Whether to label terminal ``CH3``/methyl carbon atoms explicitly.
    show_all_carbons : bool, default False
        When ``True``, display ``C`` symbols at every carbon vertex instead of
        standard skeletal omission.
    cpk_coloring : bool, default True
        Whether to color heteroatom symbols using standard CPK element colors
        (O red, N blue, S yellow, halogens green, etc.).
    color_bonds_by_atom : bool, default False
        When ``True``, split heteroatom bonds into half-segments tinted by each
        endpoint atom's CPK color.
    show_title : bool, default False
        Whether to render ``name``/``formula`` above the molecular diagram.
    box_facecolor : str or tuple of float, optional
        Optional fill color for the framing card behind an inset molecule.
    box_edgecolor : str or tuple of float, optional
        Optional border color for the framing card behind an inset molecule.
    box_edgewidth : float, default 0.9
        Border stroke width in points for the framing card.
    padding : float, default 0.16
        Fractional whitespace margin around the molecule's bounding box.
    scale : float, default 1.0
        Uniform multiplicative scale factor applied to atomic coordinates.
    offset : tuple of (float, float), default (0.0, 0.0)
        Translation ``(dx, dy)`` applied to molecular coordinates in data mode.
    auto_configure_axes : bool, default True
        When ``True`` (and not placed as an inset), automatically apply equal
        aspect ratio and hide axes spines/ticks for a clean structure canvas.
    alpha : float, default 1.0
        Overall opacity in ``[0, 1]`` for bonds, labels, and optional frame.
    zorder : int or None, optional
        Drawing order for the molecular diagram (useful when overlaying an
        inset on a spectrum).
    fontsize : float or None, optional
        Short alias for ``font_size``; takes precedence when provided.

    Returns
    -------
    Axes
        The target :class:`Axes` instance with the 2D molecule added.

    Raises
    ------
    ValueError
        If an unknown preset name is given, if ``bonds`` is passed with a
        preset, if more than one of ``box``/``inset``/``placement`` is given,
        or if ``dash_count < 1``.

    Examples
    --------
    >>> import plotato as plt
    >>> from plotato.chem import molecule2d
    >>> fig, axs = plt.subplots(1, 2, refwidth=2.8)
    >>> molecule2d(axs[0], "caffeine", show_title=True, cpk_coloring=True)
    >>> atoms = [
    ...     ("C", 0.0, 0.0),
    ...     ("C", 1.2, 0.7),
    ...     ("O", 2.4, 0.0),
    ...     ("O", 1.2, 2.0),
    ... ]
    >>> bonds = [(0, 1, "single"), (1, 2, "single"), (1, 3, "double")]
    >>> molecule2d(
    ...     axs[1],
    ...     atoms,
    ...     bonds,
    ...     name="Acetic acid",
    ...     show_title=True,
    ...     color_bonds_by_atom=True,
    ... )
    >>> fig.save("molecules_2d.svg")
    """
    handle, axes_id = _resolve_axes(ax)
    eff_dash_count = _coerce_nonneg_int(dash_count, "dash_count")
    if eff_dash_count < 1:
        raise ValueError(f"dash_count must be >= 1, got {eff_dash_count}")

    preset_name: str | None = None
    parsed_atoms: list[Any] | None = None
    parsed_bonds: list[Any] | None = None
    eff_name, eff_formula = name, formula

    if isinstance(atoms_or_preset, str):
        key = atoms_or_preset.strip().lower()
        if key not in _MOLECULE_PRESETS:
            raise ValueError(
                f"unknown molecule preset {atoms_or_preset!r}; expected 'benzene', 'caffeine', 'aspirin', or 'water'"
            )
        if bonds is not None and _normalize_bonds(bonds):
            raise ValueError("Cannot pass 'bonds' when using a named molecule preset")
        preset_name = key
    else:
        raw_atoms, raw_bonds = atoms_or_preset, bonds
        if isinstance(atoms_or_preset, Mapping) and "atoms" in atoms_or_preset:
            raw_atoms = atoms_or_preset["atoms"]
            if raw_bonds is None and "bonds" in atoms_or_preset:
                raw_bonds = atoms_or_preset["bonds"]
            if eff_name is None and atoms_or_preset.get("name") is not None:
                eff_name = str(atoms_or_preset["name"])
            if eff_formula is None and atoms_or_preset.get("formula") is not None:
                eff_formula = str(atoms_or_preset["formula"])
        parsed_atoms, parsed_bonds = (
            _normalize_atoms(raw_atoms),
            _normalize_bonds(raw_bonds),
        )
        if not parsed_atoms and parsed_bonds:
            raise ValueError("bonds cannot be non-empty when atoms is empty")

    handle.add_molecule2d(
        axes_id,
        atoms=parsed_atoms,
        bonds=parsed_bonds,
        preset=preset_name,
        name=eff_name,
        formula=eff_formula,
        placement=_resolve_molecule_placement(box, inset, box_coords, placement),
        bond_color=_normalize_color(bond_color),
        bond_width=_coerce_nonneg(bond_width, "bond_width", unwrap=True),
        bond_offset=_cfloat(bond_offset, "bond_offset"),
        wedge_half_width=_cfloat(wedge_half_width, "wedge_half_width"),
        dash_count=eff_dash_count,
        label_trim=_cfloat(label_trim, "label_trim"),
        font_size=_coerce_pos(
            fontsize if fontsize is not None else font_size, "font_size", unwrap=True
        ),
        halo_color=_normalize_color(halo_color),
        halo_width=_coerce_nonneg(halo_width, "halo_width", unwrap=True),
        show_terminal_carbons=bool(show_terminal_carbons),
        show_all_carbons=bool(show_all_carbons),
        cpk_coloring=bool(cpk_coloring),
        color_bonds_by_atom=bool(color_bonds_by_atom),
        show_title=bool(show_title),
        box_facecolor=_normalize_color(box_facecolor),
        box_edgecolor=_normalize_color(box_edgecolor),
        box_edgewidth=_coerce_nonneg(box_edgewidth, "box_edgewidth", unwrap=True),
        padding=_cfloat(padding, "padding"),
        scale=_coerce_pos(scale, "scale", unwrap=True),
        offset=_extract_point(offset, 2, _BINARY_KEYS, "offset"),
        auto_configure_axes=bool(auto_configure_axes),
        alpha=_coerce_alpha(alpha, unwrap=True),
        zorder=int(zorder) if zorder is not None else None,
    )
    return ax


__all__ = ["molecule2d", "tie_line"]
