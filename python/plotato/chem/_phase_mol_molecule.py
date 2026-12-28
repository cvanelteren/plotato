"""2D skeletal chemical structure normalization and rendering helpers for Plotato."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any, Literal, TYPE_CHECKING, TypeAlias

if TYPE_CHECKING:
    from ..axes import Axes

import numpy as np

from ..data import _is_pandas_dataframe, _is_polars_dataframe, _to_numpy_1d
from ._common import (
    coerce_alpha as _coerce_alpha,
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
    df_to_rows as _df_to_rows,
)
from ._common import (
    lower_key_map as _lower_key_map,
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
from ._phase_mol_tie_line import (
    _BINARY_KEYS,
    ColorLike,
    _cfloat,
    _extract_point,
    _is_nan,
)

MoleculePreset: TypeAlias = Literal["benzene", "caffeine", "aspirin", "water"]
BoxCoords: TypeAlias = Literal["data", "axes"]

_MOLECULE_PRESETS = frozenset(
    {"benzene", "c6h6", "caffeine", "aspirin", "water", "h2o"}
)


def _col_map_to_rows(
    mapping: Mapping[str, object], name: str
) -> list[dict[str, object]]:
    cols: dict[str, list[object]] = {}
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


def _normalize_atom_dict(raw: Mapping[str, object], idx: int) -> dict[str, Any]:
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


def _normalize_bond_order(order: object, idx: int) -> str | int:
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


def _normalize_bond_dict(raw: Mapping[str, object], idx: int) -> dict[str, Any]:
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


def _normalize_atoms(atoms: Any) -> list[dict[str, object] | tuple[str, float, float]]:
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

    parsed: list[dict[str, object] | tuple[str, float, float]] = []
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


def _normalize_bonds(bonds: Any) -> list[object] | None:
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

    parsed: list[object] = []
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
) -> object:
    if bw <= 0.0 or bh <= 0.0:
        raise ValueError(f"{label} width and height must be > 0, got ({bw}, {bh})")
    if coords == "axes":
        return ("axes_inset", [bx, by, bw, bh])
    if coords == "data":
        return ("data_box", bx, by, bw, bh)
    raise ValueError(f"box_coords must be 'data' or 'axes', got {coords!r}")


def _resolve_molecule_placement(
    box: object, inset: object, box_coords: BoxCoords, placement: object
) -> object:
    if sum(x is not None for x in (box, inset, placement)) > 1:
        raise ValueError("Specify at most one of 'box', 'inset', or 'placement'")
    if inset is not None:
        bx, by, bw, bh = _extract_point(inset, 4, (), "inset")
        return _make_box_placement(bx, by, bw, bh, "axes", "inset")
    if box is None:
        return placement
    box_u = _unwrap(box)
    if isinstance(box_u, Mapping):
        if "kind" in box_u:
            return dict(box_u)
        if "bounds_frac" in box_u or "bounds" in box_u:
            b = box_u.get("bounds_frac", box_u.get("bounds"))
            bx, by, bw, bh = _extract_point(b, 4, (), "box['bounds_frac']")
            return _make_box_placement(bx, by, bw, bh, "axes", "box")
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
    bx, by, bw, bh = _extract_point(box_u, 4, (), "box")
    return _make_box_placement(bx, by, bw, bh, box_coords, "box")


def molecule2d(
    ax: Axes,
    atoms_or_preset: MoleculePreset
    | str
    | Sequence[object]
    | Mapping[str, object]
    | Any,
    bonds: Sequence[object] | Mapping[str, object] | np.ndarray | Any | None = None,
    *,
    box: tuple[float, float, float, float]
    | Sequence[float]
    | Mapping[str, object]
    | None = None,
    inset: tuple[float, float, float, float] | Sequence[float] | None = None,
    box_coords: BoxCoords = "data",
    placement: object = None,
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
) -> object:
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
    parsed_atoms = None
    parsed_bonds = None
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
