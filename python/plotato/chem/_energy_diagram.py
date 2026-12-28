"""Bracket placement and plotting entrypoint for reaction energy diagrams."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any, TYPE_CHECKING, cast
from .._typing import ColorLike, ColorSequence, GuidePlacement

import numpy as np

from ..axes import _coerce_single_color
from ._common import (
    mapping_get as _mapping_get,
)
from ._common import (
    maybe_add_legend as _maybe_add_legend,
)
from ._common import (
    unwrap_axes as _resolve_axes,
)
from ._energy_normalize import (
    _DEFAULT_ENERGY_LABEL,
    _DEFAULT_ENERGY_SYMBOL,
    _DEFAULT_UNITS,
    _DEFAULT_YLABEL,
    BracketInput,
    ConnectorStyle,
    EnergyBracket,
    _is_single_color_spec,
    _normalize_pathways,
)

if TYPE_CHECKING:
    from ..axes import Axes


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
                [(fx, fy, f_peak, f_len), ty]
                for _ in (0,)
                if abs(fx - tx) < 0.5 * level_width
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

        def _cost(
            dx: float,
            _tx: float = tx,
            _f_key: tuple[int, int] = f_key,
            _t_key: tuple[int, int] = t_key,
            _y_lo: float = y_lo,
            _y_hi: float = y_hi,
        ) -> tuple[int, float]:
            cx = _tx + dx
            hits = sum(
                1
                for s_pw, s_idx, sx, sy, s_peak, s_len in states
                if (s_pw, s_idx) not in (_f_key, _t_key)
                and (b := _box(sx, sy, s_peak, s_len))[0] <= cx <= b[1]
                and min(_y_hi, b[3]) > max(_y_lo, b[2])
            )
            hits += sum(
                1
                for ux, uy0, uy1 in used_shafts
                if abs(cx - ux) < 0.25 * level_width
                and min(_y_hi, uy1) > max(_y_lo, uy0)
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

        pw_idx = _resolve_index(cast("int | str", raw_pw), pathways)
        br: dict[str, Any] = {
            "from_state": _resolve_index(cast("int | str", raw_from), pathways, pw_idx),
            "to_state": _resolve_index(cast("int | str", raw_to), pathways, pw_idx),
            "pathway": pw_idx,
        }
        if raw_lbl is not None:
            br["label"] = str(raw_lbl)
        off_val = (
            float(np.asarray(raw_off, dtype=np.float64))
            if (include_off and raw_off is not None)
            else None
        )
        if off_val is not None:
            br["x_offset"] = off_val
        out.append(br)
        explicit_flags.append(off_val is not None and off_val != 0.0)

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
    states_or_pathways: object,
    *,
    connectors: ConnectorStyle = "dashed",
    brackets: Sequence[BracketInput] | None = None,
    ylabel: str | None = _DEFAULT_YLABEL,
    xlabel: str | None = None,
    title: str | None = None,
    color: ColorLike | ColorSequence | None = None,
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
    legend: GuidePlacement | None = None,
    legend_kw: dict[str, object] | None = None,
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
            col_list = (
                list(color)
                if isinstance(color, Sequence)
                else np.asarray(color, dtype=object).ravel().tolist()
            )
            for pw, col in zip(pathways, col_list):
                if col is not None:
                    pw.setdefault("color", _coerce_single_color(cast("ColorLike", col)))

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
