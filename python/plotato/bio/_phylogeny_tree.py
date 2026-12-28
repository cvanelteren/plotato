"""Newick tree parsing, highlight normalization, and phylogenetic tree rendering helpers."""

from __future__ import annotations

import math
import os
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal, TYPE_CHECKING, TypeAlias, TypedDict

if TYPE_CHECKING:
    from ..axes import Axes

import numpy as np

from .. import _plotato as _native
from ..data import _get_column, _to_numpy_1d
from ._common import (
    coerce_palette_color as _coerce_color,
)
from ._common import (
    column_to_list,
    is_missing,
    is_tabular,
    pick_col,
    table_columns,
    unwrap_axes,
    unwrap_container,
)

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
    """Structured representation of a single node in a parsed Newick tree.

    Attributes
    ----------
    id : int
        Zero-based arena node index in :attr:`PhyloTreeDict.nodes`.
    name : str or None
        Taxon or internal clade name, or ``None`` if unnamed.
    branch_length : float or None
        Edge length connecting this node to its parent, or ``None`` if omitted.
    support : float or None
        Bootstrap or posterior clade support value on internal nodes, or ``None``.
    children : list of int
        Arena indices of direct child nodes (empty for leaf tips).
    parent : int or None
        Arena index of the parent node, or ``None`` for the root node.
    is_leaf : bool
        ``True`` if this node is a terminal tip with no children.

    Examples
    --------
    >>> import plotato as plt
    >>> tree = plt.bio.parse_newick("((Human:0.12,Chimp:0.10)98:0.25,Gorilla:0.35);")
    >>> leaves = [n["name"] for n in tree["nodes"] if n["is_leaf"]]
    >>> assert leaves == ["Human", "Chimp", "Gorilla"]
    """

    id: int
    name: str | None
    branch_length: float | None
    support: float | None
    children: list[int]
    parent: int | None
    is_leaf: bool


class PhyloTreeDict(TypedDict):
    """Structured arena tree dictionary returned by :func:`parse_newick`.

    Attributes
    ----------
    root : int
        Arena index of the root node inside ``nodes``.
    leaf_ids : list of int
        Arena indices of all terminal leaf tips in traversal order.
    leaf_count : int
        Total number of terminal leaf tips in the tree.
    nodes : list of PhyloNodeDict
        Flat arena list of all internal and leaf node dictionaries.

    Examples
    --------
    >>> import plotato as plt
    >>> nwk = "((Human:0.12,Chimp:0.10)98:0.25,(Mouse:0.42,Rat:0.38)95:0.18);"
    >>> tree = plt.bio.parse_newick(nwk)
    >>> leaf_names = [tree["nodes"][idx]["name"] for idx in tree["leaf_ids"]]
    >>> assert tree["leaf_count"] == 4 and leaf_names == ["Human", "Chimp", "Mouse", "Rat"]
    """

    root: int
    leaf_ids: list[int]
    leaf_count: int
    nodes: list[PhyloNodeDict]


class CladeHighlightDict(TypedDict, total=False):
    """Dictionary specification for a highlighted clade region in :func:`phylo_tree`.

    Attributes
    ----------
    node_name_or_tips : str or sequence of str
        Internal clade label or list of descendant tip names whose lowest common
        ancestor defines the shaded clade.
    tips : str or sequence of str
        Alias for ``node_name_or_tips``.
    color : color-like
        Highlight fill color (hex string, named CSS color, or RGB/RGBA tuple).
    label : str or None
        Optional text annotation placed alongside the highlighted clade.

    Examples
    --------
    >>> import plotato as plt
    >>> nwk = "(((Human:0.10,Chimp:0.11)99:0.15,Gorilla:0.24)95:0.22,(Mouse:0.35,Rat:0.31)92:0.25);"
    >>> fig, ax = plt.subplots()
    >>> coords = plt.bio.phylo_tree(
    ...     ax, nwk, highlights=[{"tips": ["Human", "Chimp", "Gorilla"], "color": "#0072B2", "label": "Hominidae"}]
    ... )
    >>> assert len(coords) == 5
    """

    node_name_or_tips: str | Sequence[str]
    tips: str | Sequence[str]
    color: Any
    label: str | None


CladeHighlightItem: TypeAlias = (
    CladeHighlightDict
    | tuple[str | Sequence[str], object]
    | tuple[str | Sequence[str], object, str | None]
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


def _normalize_tip_names(raw: object) -> list[str]:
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
    tips_raw: Any, color_raw: Any = None, label_raw: object = None
) -> dict[str, object] | None:
    tips = _normalize_tip_names(tips_raw)
    if not tips:
        return None
    entry: dict[str, Any] = {"node_name_or_tips": tips}
    if (col := _coerce_color(color_raw)) is not None:
        entry["color"] = col
    if not is_missing(label_raw) and (lbl := str(label_raw).strip()):
        entry["label"] = lbl
    return entry


def _normalize_highlights(highlights: object) -> list[dict[str, object]] | None:
    """Normalize dict, sequence, DataFrame, or tuple highlight specs for Rust."""
    if highlights is None:
        return None
    highlights = unwrap_container(highlights, unwrap_pint=False)
    normalized: list[dict[str, object]] = []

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


def parse_newick(newick: str | os.PathLike[str]) -> PhyloTreeDict:
    """Parse a Newick phylogenetic tree string or file into a structured dictionary.

    Uses Plotato's pure-Rust Newick parser to extract topology, branch lengths,
    and internal node support values into an arena-indexed dictionary.

    Parameters
    ----------
    newick : str or os.PathLike
        Newick-formatted tree string (ending with ``;``) or filesystem path to
        a UTF-8 Newick file.

    Returns
    -------
    PhyloTreeDict
        TypedDict containing ``root``, ``leaf_ids``, ``leaf_count``, and the
        flat ``nodes`` arena list of :class:`PhyloNodeDict` entries.

    Raises
    ------
    TypeError
        If ``newick`` is neither a string nor an ``os.PathLike``.
    ValueError
        If ``newick`` is empty or syntactically invalid.

    Examples
    --------
    >>> import plotato as plt
    >>> nwk = "(((Human:0.09,Chimp:0.10)99:0.14,Gorilla:0.22)96:0.25,(Mouse:0.38,Rat:0.33)94:0.20);"
    >>> parsed = plt.bio.parse_newick(nwk)
    >>> tip_names = [parsed["nodes"][idx]["name"] for idx in parsed["leaf_ids"]]
    >>> assert parsed["leaf_count"] == 5 and "Human" in tip_names
    """
    return _native.parse_newick_py(_read_newick_source(newick))  # type: ignore[no-any-return]


def phylo_tree(
    ax: Axes,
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
    """Render a phylogenetic tree onto ``ax`` and return ``{tip: (x, y)}`` coordinates.

    Supports rectangular phylograms, equal-depth cladograms, and circular/fan
    radial layouts with optional bootstrap support annotations, clade shading,
    and evolutionary distance scale bars.

    Parameters
    ----------
    ax : Axes
        Target Plotato axes onto which the phylogenetic tree is rendered.
    newick : str or os.PathLike
        Newick-formatted tree string or path to a UTF-8 Newick file.
    layout : {'rectangular', 'cladogram', 'circular'}, default 'rectangular'
        Tree geometry layout. Accepted aliases include ``'rect'``,
        ``'phylogram'``, ``'phylo'``, ``'clado'``, ``'radial'``, ``'fan'``,
        and ``'polar'``.
    ladderize : bool, default True
        Whether to sort sister subtrees by clade size for cleaner visual balance.
    use_branch_lengths : bool, default True
        Whether to scale edge lengths by Newick branch lengths (set ``False`` for
        unit-step cladogram topology).
    branch_color : color-like or None, optional
        Stroke color for tree branches (hex string, named CSS color, or RGB/RGBA).
    branch_width : float, default 1.25
        Stroke width in points for tree branches (must be finite and positive).
    tip_labels : bool, default True
        Whether to draw leaf taxon names beside each tip.
    tip_fontsize : float, default 8.5
        Font size in points for tip labels.
    tip_color : color-like or None, optional
        Text color for tip labels (hex string, named CSS color, or RGB/RGBA).
    show_support : bool, default True
        Whether to display numeric bootstrap/posterior support values on internal nodes.
    min_support : float or None, default 50.0
        Minimum support threshold required to label an internal node (``None``
        displays all non-negative support values).
    support_fontsize : float, default 6.8
        Font size in points for internal node support labels.
    support_color : color-like or None, optional
        Text color for internal node support labels (hex, named color, or RGB/RGBA).
    highlights : sequence, Mapping, DataFrame, or None, optional
        Clade highlight specifications in any of these formats: a list of
        :class:`CladeHighlightDict` dicts (keys ``node_name_or_tips``/``tips``,
        ``color``, optional ``label``), a list of ``(tips, color[, label])``
        tuples, a mapping ``{clade_or_tip: color_or_(color, label)}``, or a
        pandas/Polars DataFrame with tip, ``color``, and optional ``label`` columns.
    highlight_alpha : float, default 0.18
        Fill opacity in ``[0, 1]`` for shaded clade highlight wedges/rectangles.
    align_tip_labels : bool, default False
        Whether to align all tip labels at the outer maximum depth with dashed
        leader lines.
    show_scale_bar : bool, default True
        Whether to draw an evolutionary substitutions-per-site scale bar when
        branch lengths are used.
    circular_start_deg : float, default 90.0
        Starting polar angle in degrees for circular/fan layouts.
    circular_span_deg : float, default 345.0
        Total angular sweep in degrees for circular/fan layouts (leaving a gap
        for radial axis/scale annotations when ``< 360``).
    circular_inner_radius : float, default 0.06
        Central hollow radius fraction for circular/fan layouts.
    zorder : int, default 4
        Drawing layer order for tree branches and annotations.

    Returns
    -------
    dict of str to tuple of (float, float)
        Mapping from each non-empty tip name to its ``(x, y)`` data coordinates
        on ``ax``, suitable for pairing with :func:`align_tip_values` or
        :func:`align_tip_matrix`.

    Raises
    ------
    ValueError
        If ``newick`` is empty, ``layout`` is blank, or ``branch_width <= 0``.

    Examples
    --------
    >>> import plotato as plt
    >>> nwk = (
    ...     "(((Human:0.09,Chimp:0.10)99:0.14,Gorilla:0.22)96:0.20,"
    ...     "((Mouse:0.31,Rat:0.28)95:0.18,Rabbit:0.41)88:0.15);"
    ... )
    >>> highlights = [
    ...     {"tips": ["Human", "Chimp", "Gorilla"], "color": "#0072B2", "label": "Primates"},
    ...     {"tips": ["Mouse", "Rat"], "color": "#D55E00", "label": "Muridae"},
    ... ]
    >>> fig, ax = plt.subplots(figsize=(6.4, 3.8))
    >>> coords = plt.bio.phylo_tree(
    ...     ax,
    ...     nwk,
    ...     layout="rectangular",
    ...     highlights=highlights,
    ...     align_tip_labels=True,
    ... )
    >>> fig.save("mammalian_phylo.svg")
    """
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
