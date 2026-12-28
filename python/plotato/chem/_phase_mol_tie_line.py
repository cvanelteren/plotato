"""Binary and ternary phase-diagram tie-line (lever rule) helpers for Plotato."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any, TYPE_CHECKING, TypeAlias

if TYPE_CHECKING:
    from ..axes import Axes

import numpy as np

from ..data import _is_pandas_dataframe, _is_polars_dataframe, _to_numpy_1d
from ._common import (
    coerce_alpha as _coerce_alpha,
)
from ._common import (
    coerce_float as _coerce_float,
)
from ._common import (
    coerce_nonneg as _coerce_nonneg,
)
from ._common import (
    coerce_nonneg_int as _coerce_nonneg_int,
)
from ._common import (
    coerce_pos as _coerce_pos,
)
from ._common import (
    normalize_color_str as _normalize_color,
)
from ._common import (
    unwrap_axes as _resolve_axes,
)
from ._common import (
    unwrap_container as _unwrap,
)

ColorLike: TypeAlias = (
    str | tuple[float, float, float] | tuple[float, float, float, float]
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
    if isinstance(obj, bool):
        return False
    return isinstance(obj, (int, float, np.number)) or (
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
        and isinstance(as_dict := obj.to_dict(), Mapping)
    ):
        raw_vals = _match_keys(as_dict, candidates)

    if raw_vals is None:
        arr = _to_numpy_1d(obj)
        if arr.size != dims:
            raise ValueError(f"{name} must have length {dims}, got {arr.size}")
        vals: list[Any] = list(arr.tolist())
    else:
        vals = raw_vals

    return tuple(_cfloat(v, f"{name}[{i}]") for i, v in enumerate(vals))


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
    ax: Axes,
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
