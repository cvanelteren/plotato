"""Phylogenetic tree rendering and tip-alignment utilities for Plotato.

Provides a typed Python interface over Plotato's pure-Rust Newick parser and
phylogenetic layout engine (`parse_newick_py` and `FigureHandle.add_phylo_tree`).
"""

from __future__ import annotations

import math
import os
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal, TypeAlias, TypedDict

import numpy as np
from numpy.typing import NDArray

from .. import _plotato as _native
from ..data import _get_column, _is_pandas_dataframe, _to_numpy_1d
from ._common import (
    coerce_palette_color as _coerce_color,
    column_to_list,
    is_missing,
    is_pandas_series,
    is_tabular,
    pick_col,
    table_columns,
    unwrap_axes,
    unwrap_container,
)

__all__ = [
    "CladeHighlightDict",
    "CladeHighlightItem",
    "PhyloLayout",
    "PhyloNodeDict",
    "PhyloTreeDict",
    "align_tip_matrix",
    "align_tip_values",
    "parse_newick",
    "phylo_tree",
]

PhyloLayout: TypeAlias = Literal[
    "rectangular",
    "cladogram",
    "circular",
    "rect",
    "phylogram",
    "phylo",
    "clado",
    "radial",
    "fan",
    "polar",
]


class PhyloNodeDict(TypedDict):
    """Structured representation of a single node in a parsed Newick tree."""

    id: int
    name: str | None
    branch_length: float | None
    support: float | None
    children: list[int]
    parent: int | None
    is_leaf: bool


class PhyloTreeDict(TypedDict):
    """Structured arena tree returned by :func:`parse_newick`."""

    root: int
    leaf_ids: list[int]
    leaf_count: int
    nodes: list[PhyloNodeDict]


class CladeHighlightDict(TypedDict, total=False):
    """Dictionary specification for a highlighted clade region."""

    node_name_or_tips: str | Sequence[str]
    tips: str | Sequence[str]
    color: Any
    label: str | None


CladeHighlightItem: TypeAlias = (
    CladeHighlightDict
    | tuple[str | Sequence[str], Any]
    | tuple[str | Sequence[str], Any, str | None]
)

_HIGHLIGHT_TIP_COL_CANDIDATES = (
    "node_name_or_tips",
    "tips",
    "clade",
    "taxa",
    "species",
    "tip",
    "node",
)
_TIP_COL_CANDIDATES = (
    "tip",
    "tips",
    "taxon",
    "taxa",
    "species",
    "name",
    "label",
    "id",
)


def _read_newick_source(newick: str | os.PathLike[str]) -> str:
    if isinstance(newick, os.PathLike):
        text = Path(newick).read_text(encoding="utf-8")
    elif isinstance(newick, str):
        text = newick
    else:
        raise TypeError(
            f"newick must be a str or os.PathLike, got {type(newick).__name__}"
        )
    if not text.strip():
        raise ValueError("newick string must not be empty")
    return text


def _finite_float_or_default(
    value: Any, default: float, *, positive: bool = False
) -> float:
    if value is None:
        return default
    num = float(value)
    if not math.isfinite(num) or (positive and num <= 0.0):
        return default
    return num


def _normalize_tip_names(raw: Any) -> list[str]:
    if is_missing(raw):
        return []
    if isinstance(raw, str):
        s = raw.strip()
        return [s] if s else []
    if isinstance(raw, (bytes, bytearray)):
        raise TypeError("tip names must be str or sequence of str, not bytes")
    if (
        isinstance(raw, np.ndarray)
        or hasattr(raw, "to_numpy")
        or hasattr(raw, "to_list")
    ):
        items = _to_numpy_1d(raw).tolist()
    elif isinstance(raw, Iterable):
        items = list(raw)
    else:
        s = str(raw).strip()
        return [s] if s else []
    return [s for item in items if not is_missing(item) and (s := str(item).strip())]


def _normalize_single_highlight(
    tips_raw: Any, color_raw: Any = None, label_raw: Any = None
) -> dict[str, Any] | None:
    tips = _normalize_tip_names(tips_raw)
    if not tips:
        return None
    entry: dict[str, Any] = {"node_name_or_tips": tips}
    if (col := _coerce_color(color_raw)) is not None:
        entry["color"] = col
    if not is_missing(label_raw) and (lbl := str(label_raw).strip()):
        entry["label"] = lbl
    return entry


def _normalize_highlights(highlights: Any) -> list[dict[str, Any]] | None:
    """Normalize dict, sequence, DataFrame, or tuple highlight specs for Rust."""
    if highlights is None:
        return None
    highlights = unwrap_container(highlights, unwrap_pint=False)
    normalized: list[dict[str, Any]] = []

    if is_tabular(highlights):
        cols = table_columns(highlights)
        tip_col = pick_col(cols, _HIGHLIGHT_TIP_COL_CANDIDATES, case_insensitive=False)
        if tip_col is None:
            raise ValueError(
                "highlight table must contain one of "
                f"{_HIGHLIGHT_TIP_COL_CANDIDATES!r}; got columns {cols!r}"
            )
        tip_vals = column_to_list(_get_column(highlights, tip_col))
        color_vals = (
            column_to_list(_get_column(highlights, "color"))
            if "color" in cols
            else [None] * len(tip_vals)
        )
        label_vals = (
            column_to_list(_get_column(highlights, "label"))
            if "label" in cols
            else [None] * len(tip_vals)
        )
        for t_raw, c_raw, l_raw in zip(tip_vals, color_vals, label_vals):
            if (item := _normalize_single_highlight(t_raw, c_raw, l_raw)) is not None:
                normalized.append(item)
        return normalized or None

    if isinstance(highlights, Mapping):
        if "node_name_or_tips" in highlights or "tips" in highlights:
            item = _normalize_single_highlight(
                highlights.get("node_name_or_tips", highlights.get("tips")),
                highlights.get("color"),
                highlights.get("label"),
            )
            return [item] if item is not None else None

        for clade_key, style_val in highlights.items():
            if isinstance(style_val, Mapping):
                c_raw, l_raw = style_val.get("color"), style_val.get("label")
            elif (
                isinstance(style_val, tuple)
                and len(style_val) == 2
                and (isinstance(style_val[1], str) or style_val[1] is None)
                and not isinstance(style_val[0], (int, float))
            ):
                c_raw, l_raw = style_val
            else:
                c_raw, l_raw = style_val, None
            if (
                item := _normalize_single_highlight(clade_key, c_raw, l_raw)
            ) is not None:
                normalized.append(item)
        return normalized or None

    if isinstance(highlights, (str, bytes, bytearray)):
        raise TypeError(
            "highlights must be a sequence, mapping, or DataFrame of clade specs, not str/bytes"
        )
    if not isinstance(highlights, Iterable):
        raise TypeError(f"highlights must be iterable, got {type(highlights).__name__}")

    for idx, entry in enumerate(highlights):
        if isinstance(entry, Mapping):
            tips_raw = entry.get("node_name_or_tips", entry.get("tips"))
            if tips_raw is None:
                raise ValueError(
                    f"highlight dict at index {idx} requires 'node_name_or_tips' or 'tips'"
                )
            item = _normalize_single_highlight(
                tips_raw, entry.get("color"), entry.get("label")
            )
        elif isinstance(entry, (tuple, list, np.ndarray)):
            seq = entry.tolist() if isinstance(entry, np.ndarray) else list(entry)
            if len(seq) not in (2, 3):
                raise ValueError(
                    f"highlight tuple at index {idx} must have length 2 or 3, got {len(seq)}"
                )
            item = _normalize_single_highlight(
                seq[0], seq[1], seq[2] if len(seq) == 3 else None
            )
        else:
            raise TypeError(
                f"invalid highlight specification at index {idx}: {entry!r}"
            )
        if item is not None:
            normalized.append(item)

    return normalized or None


def _extract_tip_index_and_column_names(
    data: Any, tip_col: str | None
) -> tuple[list[str] | None, list[str]]:
    cols = table_columns(data)
    resolved_tip_col = tip_col
    if resolved_tip_col is None:
        if not _is_pandas_dataframe(data) or (
            getattr(data.index, "name", None) is None
            and type(data.index).__name__ == "RangeIndex"
        ):
            resolved_tip_col = pick_col(
                cols, _TIP_COL_CANDIDATES, case_insensitive=False
            )

    if resolved_tip_col is not None:
        if resolved_tip_col not in cols:
            raise KeyError(f"tip column {resolved_tip_col!r} not found in {cols!r}")
        raw_tips = _to_numpy_1d(_get_column(data, resolved_tip_col)).tolist()
        return (
            ["" if is_missing(v) else str(v) for v in raw_tips],
            [c for c in cols if c != resolved_tip_col],
        )
    if _is_pandas_dataframe(data):
        return [str(v) for v in data.index.tolist()], cols
    return None, cols


def _unpack_tip_coords(
    tip_coords: Mapping[str, tuple[float, float]],
) -> tuple[list[str], NDArray[np.float64], NDArray[np.float64]]:
    ordered_tips = list(tip_coords.keys())
    xs = np.asarray([float(tip_coords[t][0]) for t in ordered_tips], dtype=np.float64)
    ys = np.asarray([float(tip_coords[t][1]) for t in ordered_tips], dtype=np.float64)
    return ordered_tips, xs, ys


def _resolve_row_tips(
    row_tips: list[str] | None,
    tips: Sequence[str] | NDArray[Any] | None,
    n_rows: int,
    ordered_tips: list[str],
    *,
    source_desc: str,
) -> list[str]:
    if row_tips is not None:
        return row_tips
    if tips is not None:
        tip_list = _normalize_tip_names(tips)
        if len(tip_list) != n_rows:
            raise ValueError(
                f"tips length ({len(tip_list)}) must match {source_desc} ({n_rows})"
            )
        return tip_list
    if n_rows == len(ordered_tips):
        return ordered_tips
    raise ValueError(
        f"Could not infer tip names ({source_desc}={n_rows}, tips={len(ordered_tips)}); "
        "specify tip_col or tips"
    )


def parse_newick(newick: str | os.PathLike[str]) -> PhyloTreeDict:
    """Parse a Newick phylogenetic tree string or file into a structured dictionary."""
    return _native.parse_newick_py(_read_newick_source(newick))  # type: ignore[no-any-return]


def phylo_tree(
    ax: Any,
    newick: str | os.PathLike[str],
    *,
    layout: PhyloLayout | str = "rectangular",
    ladderize: bool = True,
    use_branch_lengths: bool = True,
    branch_color: Any = None,
    branch_width: float = 1.25,
    tip_labels: bool = True,
    tip_fontsize: float = 8.5,
    tip_color: Any = None,
    show_support: bool = True,
    min_support: float | None = 50.0,
    support_fontsize: float = 6.8,
    support_color: Any = None,
    highlights: Any = None,
    highlight_alpha: float = 0.18,
    align_tip_labels: bool = False,
    show_scale_bar: bool = True,
    circular_start_deg: float = 90.0,
    circular_span_deg: float = 345.0,
    circular_inner_radius: float = 0.06,
    zorder: int = 4,
) -> dict[str, tuple[float, float]]:
    """Render a phylogenetic tree onto ``ax`` and return ``{tip: (x, y)}`` coordinates."""
    handle, axes_id = unwrap_axes(ax, required_method="add_phylo_tree")
    text = _read_newick_source(newick)
    if not isinstance(layout, str) or not layout.strip():
        raise ValueError(f"layout must be a non-empty string, got {layout!r}")

    eff_bw = float(branch_width)
    if not math.isfinite(eff_bw) or eff_bw <= 0.0:
        raise ValueError(f"branch_width must be finite and > 0, got {branch_width!r}")
    eff_ha = float(highlight_alpha)
    if not math.isfinite(eff_ha):
        raise ValueError(f"highlight_alpha must be finite, got {highlight_alpha!r}")

    raw_coords: list[tuple[str, float, float]] = handle.add_phylo_tree(
        axes_id,
        text,
        layout=layout.strip(),
        ladderize=bool(ladderize),
        use_branch_lengths=bool(use_branch_lengths),
        branch_color=_coerce_color(branch_color),
        branch_width=eff_bw,
        show_tip_labels=bool(tip_labels),
        tip_fontsize=_finite_float_or_default(tip_fontsize, 8.5, positive=True),
        tip_color=_coerce_color(tip_color),
        show_support=bool(show_support),
        min_support=_finite_float_or_default(min_support, 0.0),
        support_fontsize=_finite_float_or_default(support_fontsize, 6.8, positive=True),
        support_color=_coerce_color(support_color),
        clade_highlights=_normalize_highlights(highlights),
        highlight_alpha=min(1.0, max(0.0, eff_ha)),
        align_tip_labels=bool(align_tip_labels),
        show_scale_bar=bool(show_scale_bar),
        circular_start_deg=_finite_float_or_default(circular_start_deg, 90.0),
        circular_span_deg=_finite_float_or_default(circular_span_deg, 345.0),
        circular_inner_radius=_finite_float_or_default(circular_inner_radius, 0.06),
        zorder=int(zorder),
    )
    return {tip: (float(x), float(y)) for tip, x, y in raw_coords if tip}


def align_tip_values(
    tip_coords: Mapping[str, tuple[float, float]],
    values: Any,
    *,
    tips: Sequence[str] | NDArray[Any] | None = None,
    tip_col: str | None = None,
    value_col: str | None = None,
    fill_value: Any = float("nan"),
) -> tuple[list[str], NDArray[np.float64], NDArray[np.float64], NDArray[Any]]:
    """Align a 1D NumPy/Pandas/Polars metadata vector to ``phylo_tree`` tip coordinates."""
    ordered_tips, xs, ys = _unpack_tip_coords(tip_coords)
    if not ordered_tips:
        return [], xs, ys, np.empty(0, dtype=np.float64)

    values = unwrap_container(values, unwrap_pint=False)
    if isinstance(values, Mapping):
        lookup = {str(k): v for k, v in values.items()}
    elif is_pandas_series(values):
        lookup = dict(
            zip([str(k) for k in values.index.tolist()], _to_numpy_1d(values).tolist())
        )
    elif is_tabular(values):
        row_tips, value_cols = _extract_tip_index_and_column_names(values, tip_col)
        target_col = value_col
        if target_col is None:
            if len(value_cols) == 1:
                target_col = value_cols[0]
            else:
                raise ValueError(
                    f"value_col must be specified when table has multiple columns: {value_cols!r}"
                )
        elif target_col not in table_columns(values):
            raise KeyError(f"value column {target_col!r} not found in table")
        col_vals = _to_numpy_1d(_get_column(values, target_col)).tolist()
        resolved = _resolve_row_tips(
            row_tips, tips, len(col_vals), ordered_tips, source_desc="values length"
        )
        lookup = {t: v for t, v in zip(resolved, col_vals) if t}
    else:
        arr_vals = _to_numpy_1d(values).tolist()
        resolved = _resolve_row_tips(
            None, tips, len(arr_vals), ordered_tips, source_desc="values length"
        )
        lookup = dict(zip(resolved, arr_vals))

    vals = [lookup.get(tip, fill_value) for tip in ordered_tips]
    try:
        aligned: NDArray[Any] = np.asarray(vals, dtype=np.float64)
    except (TypeError, ValueError):
        aligned = np.asarray(vals)
    return ordered_tips, xs, ys, aligned


def align_tip_matrix(
    tip_coords: Mapping[str, tuple[float, float]],
    matrix: Any,
    *,
    tips: Sequence[str] | NDArray[Any] | None = None,
    tip_col: str | None = None,
    value_cols: Sequence[str] | None = None,
    fill_value: float = float("nan"),
) -> tuple[
    list[str],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    list[str],
]:
    """Align a 2D NumPy/Pandas/Polars feature matrix to ``phylo_tree`` tip coordinates."""
    ordered_tips, xs, ys = _unpack_tip_coords(tip_coords)
    if not ordered_tips:
        return [], xs, ys, np.empty((0, 0), dtype=np.float64), []

    matrix = unwrap_container(matrix, unwrap_pint=False)
    if is_tabular(matrix):
        row_tips, default_cols = _extract_tip_index_and_column_names(matrix, tip_col)
        cols = list(value_cols) if value_cols is not None else default_cols
        all_cols = set(table_columns(matrix))
        for c in cols:
            if c not in all_cols:
                raise KeyError(f"column {c!r} not found in table")
        if not cols:
            return (
                ordered_tips,
                xs,
                ys,
                np.empty((len(ordered_tips), 0), dtype=np.float64),
                [],
            )
        mat = np.column_stack(
            [
                np.asarray(_to_numpy_1d(_get_column(matrix, c)), dtype=np.float64)
                for c in cols
            ]
        )
        row_source = _resolve_row_tips(
            row_tips, tips, mat.shape[0], ordered_tips, source_desc="matrix rows"
        )
    else:
        mat = np.asarray(matrix, dtype=np.float64)
        if mat.ndim != 2:
            raise ValueError(f"matrix must be 2D, got shape {mat.shape}")
        cols = (
            list(value_cols)
            if value_cols is not None
            else [f"col_{i}" for i in range(mat.shape[1])]
        )
        row_source = _resolve_row_tips(
            None, tips, mat.shape[0], ordered_tips, source_desc="matrix rows"
        )

    row_index = {t: i for i, t in enumerate(row_source) if t}
    out = np.full(
        (len(ordered_tips), mat.shape[1]), float(fill_value), dtype=np.float64
    )
    for out_i, tip in enumerate(ordered_tips):
        if (src_i := row_index.get(tip)) is not None:
            out[out_i, :] = mat[src_i, :]
    return ordered_tips, xs, ys, out, cols
