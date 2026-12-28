"""UpSet set-intersection parsing and plotting helpers."""

from __future__ import annotations

from collections.abc import Hashable, Iterable, Mapping, Sequence
from typing import Any

import numpy as np

from .._bridge import figure_bridge
from ..figure import Figure, subplots
from ._common import (
    is_missing,
    unwrap_container,
)
from ._common import (
    normalize_color_str as _coerce_color,
)
from ._genomics_common import (
    _UPSET_SORT_MAP,
    UpSetIntersection,
    UpSetResult,
    _is_df,
    _UpSetSortInput,
)


def _indicator_matrix_to_masks(arr: np.ndarray) -> list[int]:
    n_rows, n_cols = arr.shape
    is_bool = arr.dtype == np.bool_
    masks = [0] * n_rows
    for r in range(n_rows):
        m = 0
        for c in range(n_cols):
            val = arr[r, c]
            if bool(val) if is_bool else (not is_missing(val) and bool(val)):
                m |= 1 << c
        masks[r] = m
    return masks


def _parse_upset_memberships(
    memberships: Any, set_names: Sequence[str] | None
) -> tuple[list[str], list[int] | None, list[list[str]] | None]:
    src = unwrap_container(memberships, unwrap_pint=True)

    if isinstance(src, Mapping):
        names = [str(k) for k in src]
        if len(names) > 64:
            raise ValueError(f"upset supports at most 64 sets, got {len(names)}")
        item_masks: dict[Hashable, int] = {}
        for s_idx, elements in enumerate(src.values()):
            bit = 1 << s_idx
            for el in elements:
                if not is_missing(el):
                    item_masks[el] = item_masks.get(el, 0) | bit
        return names, list(item_masks.values()), None

    if _is_df(src):
        names = (
            [str(s) for s in set_names]
            if set_names is not None
            else [str(c) for c in src.columns]
        )
        if len(names) > 64:
            raise ValueError(f"upset supports at most 64 sets, got {len(names)}")
        try:
            np_arr = np.asarray(src.to_numpy())
        except TypeError:
            np_arr = np.asarray(src.to_numpy(zero_copy_only=False))
        if np_arr.ndim != 2 or np_arr.shape[1] != len(names):
            raise ValueError(
                f"upset: indicator matrix shape {np_arr.shape} does not match {len(names)} set names"
            )
        return names, _indicator_matrix_to_masks(np_arr), None

    if hasattr(src, "index") and hasattr(getattr(src, "index", None), "levels"):
        idx = src.index
        names = (
            [str(s) for s in set_names]
            if set_names is not None
            else [
                str(n) if n is not None else f"Set {i}" for i, n in enumerate(idx.names)
            ]
        )
        if len(names) > 64:
            raise ValueError(f"upset supports at most 64 sets, got {len(names)}")
        masks: list[int] = []
        for tup, val in zip(idx.tolist(), np.asarray(src.to_numpy()).tolist()):
            tup = tup if isinstance(tup, tuple) else (tup,)
            mask = sum(
                1 << bit_i
                for bit_i, flag in enumerate(tup)
                if not is_missing(flag) and bool(flag)
            )
            if is_missing(val) or isinstance(val, bool):
                rep = 1 if (not is_missing(val) and bool(val)) else 0
            else:
                rep = max(0, round(float(val)))
            masks.extend([mask] * rep)
        return names, masks, None

    if isinstance(src, np.ndarray) and src.ndim == 2:
        n_sets = src.shape[1]
        names = (
            [str(s) for s in set_names]
            if set_names is not None
            else [f"Set {i}" for i in range(n_sets)]
        )
        if len(names) > 64:
            raise ValueError(f"upset supports at most 64 sets, got {len(names)}")
        if len(names) != n_sets:
            raise ValueError(
                f"upset: set_names length ({len(names)}) != indicator columns ({n_sets})"
            )
        return names, _indicator_matrix_to_masks(src), None

    seq = list(src) if not isinstance(src, (str, bytes)) else []
    if not seq:
        return ([str(s) for s in set_names] if set_names is not None else []), [], None

    if set_names is not None:
        names = [str(s) for s in set_names]
        if len(names) > 64:
            raise ValueError(f"upset supports at most 64 sets, got {len(names)}")
        if all(
            isinstance(x, (int, np.integer)) and not isinstance(x, bool) for x in seq
        ):
            return names, [int(x) for x in seq], None
        if len(seq) == len(names) and all(
            isinstance(x, Iterable) and not isinstance(x, (str, bytes)) for x in seq
        ):
            return (
                names,
                None,
                [[str(el) for el in grp if not is_missing(el)] for grp in seq],
            )

    seen_names: list[str] = []
    name_to_bit: dict[str, int] = {}
    if set_names is not None:
        for nm in set_names:
            s_nm = str(nm)
            if s_nm not in name_to_bit:
                name_to_bit[s_nm] = len(seen_names)
                seen_names.append(s_nm)

    masks_out: list[int] = []
    for entry in seq:
        if entry is None:
            masks_out.append(0)
            continue
        if isinstance(entry, (str, bytes)):
            entry_items: Iterable[Any] = [entry]
        elif isinstance(entry, Iterable):
            entry_items = entry
        else:
            raise TypeError(
                f"upset: each membership entry must be an iterable of set names, got {type(entry).__name__}"
            )
        mask = 0
        for raw_nm in entry_items:
            if is_missing(raw_nm):
                continue
            s_nm = (
                raw_nm.decode("utf-8", errors="replace")
                if isinstance(raw_nm, bytes)
                else str(raw_nm)
            )
            if not s_nm:
                continue
            if s_nm not in name_to_bit:
                if set_names is not None:
                    continue
                if len(seen_names) >= 64:
                    raise ValueError("upset supports at most 64 distinct sets")
                name_to_bit[s_nm] = len(seen_names)
                seen_names.append(s_nm)
            mask |= 1 << name_to_bit[s_nm]
        masks_out.append(mask)

    return seen_names, masks_out, None


def upset(
    memberships: Any,
    *,
    set_names: Sequence[str] | None = None,
    sort_by: _UpSetSortInput = "cardinality",
    min_subset_size: int = 1,
    min_degree: int = 1,
    max_subsets: int | None = 20,
    figsize: tuple[float, float] | None = None,
    fig: Figure | None = None,
    theme: str | None = None,
    dpi: float | None = None,
    show_set_sizes: bool = True,
    width_ratios: tuple[float, float] | Sequence[float] | None = None,
    height_ratios: tuple[float, float] | Sequence[float] | None = None,
    wspace: float | str | None = None,
    hspace: float | str | None = 0.5,
    bar_color: Any = None,
    set_size_color: Any = None,
    active_dot_color: Any = None,
    inactive_dot_color: Any = None,
    stripe_color: Any = None,
    stripe_alpha: float = 0.08,
    dot_size: float = 52.0,
    connector_linewidth: float = 2.0,
    bar_width: float = 0.62,
    show_counts: bool = True,
    count_fontsize: float = 7.5,
    invert_set_size_x: bool = True,
    show_set_labels_on_matrix: bool = True,
    show_set_labels_on_bars: bool = False,
    title: str | None = None,
) -> UpSetResult:
    """Create a synchronized multi-panel UpSet set-intersection diagram.

    Plots exclusive intersection cardinalities (top bar panel), a binary
    set-membership dot matrix with vertical connectors (bottom-right), and
    optional horizontal set-size bars (bottom-left) aligned on shared
    categorical coordinates.

    Parameters
    ----------
    memberships : dict, DataFrame, Series, ndarray, or sequence
        Set-membership data in any of 7 supported formats (capped at 64 sets):

        1. ``Mapping[str, Iterable[Hashable]]`` mapping each set name to its
           collection of elements, for example
           ``{"RNA-seq": {"TP53", "BRCA1"}, "ATAC-seq": {"TP53", "MYC"}}``.
        2. 2D boolean or 0/1 DataFrame (pandas or Polars) of shape
           ``(n_items, n_sets)``; column names supply set labels unless
           ``set_names`` is provided.
        3. MultiIndex-indexed Series of intersection counts (``upsetplot``
           convention), where boolean MultiIndex levels indicate set membership
           and Series values give non-negative intersection counts.
        4. 2D NumPy ``ndarray`` of shape ``(n_items, n_sets)`` with boolean or
           0/1 entries (uses ``set_names`` or defaults to ``"Set 0"``, ...).
        5. 1D sequence of integer bitmasks where bit ``i`` (``1 << i``) marks
           membership in ``set_names[i]``; requires ``set_names``.
        6. Sequence of per-set element iterables aligned with ``set_names``
           (``len(memberships) == len(set_names)``); requires ``set_names``.
        7. Sequence of per-item set-name iterables, for example
           ``[["RNA-seq", "ATAC-seq"], ["ATAC-seq"], None]`` where ``None`` or
           an empty iterable denotes an element in zero sets.
    set_names : sequence of str, optional
        Explicit ordered set labels. Required for integer bitmask and
        per-set-iterable inputs; overrides DataFrame column names or MultiIndex
        level names when provided.
    sort_by : {'cardinality', 'frequency', 'degree', 'degree_desc'}, default 'cardinality'
        Ordering rule for intersection columns along the x-axis. Aliases
        ``'freq'``, ``'count'``, ``'size'`` map to ``'frequency'`` (descending
        intersection count); ``'degree_asc'``/``'asc'`` map to ``'degree'``;
        ``'degreedesc'``/``'desc'`` map to ``'degree_desc'``.
    min_subset_size : int, default 1
        Drop exclusive intersections containing fewer than this many elements.
    min_degree : int, default 1
        Minimum number of active sets required for an intersection column to
        be displayed.
    max_subsets : int or None, default 20
        Maximum number of intersection columns to render after sorting
        (``None`` displays every qualifying intersection).
    figsize : tuple of (float, float), optional
        Figure width and height in inches. Defaults to ``(8.4, 4.8)`` when
        ``show_set_sizes=True`` and ``(6.8, 4.8)`` otherwise.
    fig : Figure, optional
        Existing Plotato :class:`Figure` to populate instead of creating a new
        figure.
    theme : str, optional
        Named Plotato theme applied to the newly created figure.
    dpi : float, optional
        Resolution in dots per inch for raster exports of the created figure.
    show_set_sizes : bool, default True
        Whether to include the bottom-left horizontal bar panel showing total
        cardinality of each set.
    width_ratios : sequence of float, optional
        Two-element horizontal panel ratio ``(set_sizes_width, matrix_width)``
        when ``show_set_sizes=True``. Defaults to ``[1.0, 2.7]``.
    height_ratios : sequence of float, optional
        Two-element vertical panel ratio ``(bars_height, matrix_height)``.
        Defaults to ``[1.65, 1.0]``.
    wspace : float or str, optional
        Horizontal spacing between the set-sizes panel and matrix panel.
    hspace : float or str, default 0.5
        Vertical spacing between the intersection bar panel and dot matrix.
    bar_color : color-like or None, optional
        Fill color for intersection cardinality bars (hex string, named CSS
        color, or RGB/RGBA tuple).
    set_size_color : color-like or None, optional
        Fill color for horizontal set-size bars (hex string, named CSS color,
        or RGB/RGBA tuple).
    active_dot_color : color-like or None, optional
        Fill color for active membership dots and vertical connector segments
        (hex string, named CSS color, or RGB/RGBA tuple).
    inactive_dot_color : color-like or None, optional
        Fill color for inactive (unselected) matrix dots (hex string, named CSS
        color, or RGB/RGBA tuple).
    stripe_color : color-like or None, optional
        Alternating row-shading color behind the dot matrix (hex string, named
        CSS color, or RGB/RGBA tuple).
    stripe_alpha : float, default 0.08
        Opacity in ``[0, 1]`` for alternating row stripes in the dot matrix.
    dot_size : float, default 52.0
        Area in square points of matrix membership dots.
    connector_linewidth : float, default 2.0
        Stroke width in points of vertical lines connecting active dots in each
        intersection column.
    bar_width : float, default 0.62
        Relative bar width in ``(0, 1]`` for both intersection and set-size bars.
    show_counts : bool, default True
        Whether to print numeric cardinality labels above each intersection bar.
    count_fontsize : float, default 7.5
        Font size in points for cardinality bar annotations.
    invert_set_size_x : bool, default True
        Whether to point set-size bars leftward toward the dot matrix (classic
        UpSet orientation).
    show_set_labels_on_matrix : bool, default True
        Whether to show set names along the dot-matrix y-axis.
    show_set_labels_on_bars : bool, default False
        Whether to show set names along the horizontal set-size bar y-axis.
    title : str, optional
        Figure suptitle placed above the UpSet panels.

    Returns
    -------
    UpSetResult
        Result container exposing ``fig``, ``bars_ax``, ``matrix_ax``,
        ``set_sizes_ax``, ``set_names``, ``set_sizes``, and ``intersections``.

    Raises
    ------
    ValueError
        If ``sort_by`` is unrecognized, more than 64 sets are provided, or
        matrix dimensions do not match ``set_names``.
    TypeError
        If a per-item membership sequence contains non-iterable entries.

    Examples
    --------
    >>> import plotato as plt
    >>> gene_sets = {
    ...     "RNA-seq DE": {"TP53", "BRCA1", "MYC", "EGFR", "KRAS", "CDK2", "MDM2", "RB1"},
    ...     "ATAC-seq Peaks": {"TP53", "MYC", "EGFR", "SOX2", "NANOG", "CDK2", "KLF4"},
    ...     "ChIP-seq H3K27ac": {"TP53", "MYC", "SOX2", "NANOG", "BRCA1", "EP300"},
    ...     "CRISPR Essential": {"TP53", "MYC", "CDK2", "RB1", "MDM2", "AURKA"},
    ... }
    >>> res = plt.upset(
    ...     gene_sets,
    ...     sort_by="cardinality",
    ...     min_subset_size=1,
    ...     show_set_sizes=True,
    ...     title="Multi-Omics Target Overlap (4 Assays)",
    ... )
    >>> res.fig.save("multiomics_upset.svg")
    """
    eff_sort = _UPSET_SORT_MAP.get(str(sort_by).strip().lower())
    if eff_sort is None:
        raise ValueError(
            f"Unknown sort_by={sort_by!r}; expected 'cardinality', 'frequency', 'degree', or 'degree_desc'"
        )

    names, masks, sets = _parse_upset_memberships(memberships, set_names)
    sub_kw: dict[str, Any] = {
        "figsize": figsize
        if figsize is not None
        else (8.4 if show_set_sizes else 6.8, 4.8),
        "share": False,
        "hspace": hspace,
        "height_ratios": list(height_ratios)
        if height_ratios is not None
        else [1.65, 1.0],
        "array": [[0, 1], [2, 3]] if show_set_sizes else [[1], [2]],
    }
    if show_set_sizes:
        sub_kw["width_ratios"] = (
            list(width_ratios) if width_ratios is not None else [1.0, 2.7]
        )
    if wspace is not None:
        sub_kw["wspace"] = wspace
    if theme is not None:
        sub_kw["theme"] = theme
    if dpi is not None:
        sub_kw["dpi"] = float(dpi)

    if fig is None:
        out_fig, axs = subplots(**sub_kw)
    else:
        out_fig, axs = fig, fig.subplots(**sub_kw)

    bars_ax, set_sizes_ax, matrix_ax = (
        (axs[0], axs[1], axs[2]) if show_set_sizes else (axs[0], None, axs[1])
    )

    raw_res = figure_bridge(out_fig).call(
        "add_upset_panels",
        bars_ax._id,
        matrix_ax._id,
        names,
        masks=masks,
        sets=sets,
        set_sizes_axes_id=set_sizes_ax._id if set_sizes_ax is not None else None,
        sort_by=eff_sort,
        min_count=max(0, int(min_subset_size)),
        min_degree=max(0, int(min_degree)),
        max_intersections=max(0, int(max_subsets)) if max_subsets is not None else None,
        bar_color=_coerce_color(bar_color),
        set_size_color=_coerce_color(set_size_color),
        active_dot_color=_coerce_color(active_dot_color),
        inactive_dot_color=_coerce_color(inactive_dot_color),
        stripe_color=_coerce_color(stripe_color),
        stripe_alpha=float(stripe_alpha),
        dot_size=float(dot_size),
        connector_linewidth=float(connector_linewidth),
        bar_width=float(bar_width),
        show_counts=bool(show_counts),
        count_fontsize=float(count_fontsize),
        invert_set_size_x=bool(invert_set_size_x),
        show_set_labels_on_matrix=bool(show_set_labels_on_matrix),
        show_set_labels_on_bars=bool(show_set_labels_on_bars),
    )

    if title is not None:
        out_fig.format(suptitle=title)

    res_names = [str(s) for s in raw_res["set_names"]]
    return UpSetResult(
        fig=out_fig,
        bars_ax=bars_ax,
        matrix_ax=matrix_ax,
        set_sizes_ax=set_sizes_ax,
        set_names=res_names,
        set_sizes=[int(v) for v in raw_res["set_sizes"]],
        intersections=[
            UpSetIntersection(
                mask=int(item["mask"]),
                count=int(item["count"]),
                degree=int(item["degree"]),
                member_sets=tuple(int(idx) for idx in item["member_sets"]),
                set_names=tuple(res_names[int(idx)] for idx in item["member_sets"]),
            )
            for item in raw_res["intersections"]
        ],
    )
