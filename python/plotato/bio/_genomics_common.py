"""Shared dataclasses and array/table coercion helpers for genomics plots."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal
from .._typing import ColormapLike

import numpy as np

from ..axes import Axes
from ..colors import resolve_cmap_name
from ..data import _is_pandas_dataframe, _is_polars_dataframe
from ..figure import Figure
from ._common import (
    FigureResultMixin,
    column_to_list,
    is_missing,
    unwrap_container,
)
from ._common import (
    to_float_1d as _common_to_float_1d,
)

_UpSetSortInput = Literal[
    "cardinality",
    "frequency",
    "freq",
    "count",
    "size",
    "degree",
    "degree_asc",
    "asc",
    "degree_desc",
    "degreedesc",
    "desc",
]

_UPSET_SORT_MAP: dict[str, str] = {
    "cardinality": "frequency",
    "frequency": "frequency",
    "freq": "frequency",
    "count": "frequency",
    "size": "frequency",
    "degree": "degree",
    "degree_asc": "degree",
    "asc": "degree",
    "degree_desc": "degree_desc",
    "degreedesc": "degree_desc",
    "desc": "degree_desc",
}


@dataclass(frozen=True)
class UpSetIntersection:
    """Single exclusive set intersection entry from an UpSet decomposition.

    Parameters
    ----------
    mask : int
        Bitmask encoding active set membership, where bit ``i`` (``1 << i``)
        indicates inclusion in ``set_names[i]``.
    count : int
        Number of items belonging exclusively to this set combination.
    degree : int
        Number of sets participating in this intersection (popcount of ``mask``).
    member_sets : tuple of int
        Zero-based indices of the active sets in this intersection.
    set_names : tuple of str
        Names of the active sets corresponding to ``member_sets``.

    Examples
    --------
    >>> import plotato as plt
    >>> gene_sets = {
    ...     "RNA-seq DE": {"TP53", "BRCA1", "MYC", "EGFR", "KRAS", "CDK2"},
    ...     "ATAC-seq Peaks": {"TP53", "MYC", "EGFR", "SOX2", "CDK2"},
    ...     "CRISPR Essential": {"TP53", "MYC", "CDK2", "RB1", "MDM2"},
    ... }
    >>> res = plt.upset(gene_sets, min_subset_size=1)
    >>> top = res.intersections[0]
    >>> assert top.count >= 1 and top.degree == len(top.set_names)
    """

    mask: int
    count: int
    degree: int
    member_sets: tuple[int, ...]
    set_names: tuple[str, ...]


@dataclass
class UpSetResult(FigureResultMixin):
    """Container returned by :func:`upset` holding the figure, axes, and intersection counts.

    Parameters
    ----------
    fig : Figure
        Parent Plotato figure containing the synchronized UpSet panels.
    bars_ax : Axes
        Top panel axes displaying exclusive intersection cardinality bars.
    matrix_ax : Axes
        Bottom-right axes displaying the set-membership dot matrix and connectors.
    set_sizes_ax : Axes or None
        Bottom-left horizontal bar axes showing total set sizes, or ``None``
        when ``show_set_sizes=False``.
    set_names : list of str
        Ordered list of set labels rendered along the matrix rows.
    set_sizes : list of int
        Total item count for each set in ``set_names``.
    intersections : list of UpSetIntersection
        Filtered and sorted exclusive intersections rendered as matrix columns.

    Examples
    --------
    >>> import plotato as plt
    >>> gene_sets = {
    ...     "RNA-seq DE": {"TP53", "BRCA1", "MYC", "EGFR", "KRAS", "CDK2"},
    ...     "ATAC-seq Peaks": {"TP53", "MYC", "EGFR", "SOX2", "CDK2"},
    ...     "CRISPR Essential": {"TP53", "MYC", "CDK2", "RB1", "MDM2"},
    ... }
    >>> res = plt.upset(gene_sets, title="Multi-Omics Target Overlap")
    >>> res.format(suptitle="Multi-Omics Target Overlap (3 Assays)")
    >>> assert len(res.axes) == 3 and len(res.intersections) >= 1
    """

    fig: Figure
    bars_ax: Axes
    matrix_ax: Axes
    set_sizes_ax: Axes | None
    set_names: list[str]
    set_sizes: list[int]
    intersections: list[UpSetIntersection]

    @property
    def axes(self) -> tuple[Axes, ...]:
        """Active subplot axes in creation order (``bars_ax``, optional ``set_sizes_ax``, ``matrix_ax``)."""
        if self.set_sizes_ax is not None:
            return (self.bars_ax, self.set_sizes_ax, self.matrix_ax)
        return (self.bars_ax, self.matrix_ax)

    def format(self, **kwargs: Any) -> UpSetResult:
        """Forward figure-level formatting options to :attr:`fig`.

        Parameters
        ----------
        **kwargs : Any
            Keyword arguments forwarded directly to :meth:`Figure.format`, such as
            ``suptitle``, ``abc``, ``facecolor``, or spacing overrides.

        Returns
        -------
        UpSetResult
            This ``UpSetResult`` instance for method chaining.

        Examples
        --------
        >>> import plotato as plt
        >>> assays = {
        ...     "RNA-seq DE": {"TP53", "BRCA1", "MYC", "EGFR", "CDK2"},
        ...     "ATAC-seq": {"TP53", "MYC", "SOX2", "CDK2"},
        ...     "CRISPR": {"TP53", "MYC", "RB1", "CDK2"},
        ... }
        >>> res = plt.upset(assays).format(suptitle="Assay Intersection Summary")
        >>> res.fig.save("upset_formatted.svg")
        """
        self.fig.format(**kwargs)
        return self

    def to_json(self) -> str:
        """Serialize the underlying figure specification as a JSON string.

        Returns
        -------
        str
            Plotato scene-specification JSON for :attr:`fig`.

        Examples
        --------
        >>> import plotato as plt
        >>> assays = {
        ...     "RNA-seq DE": {"TP53", "BRCA1", "MYC", "EGFR", "CDK2"},
        ...     "ATAC-seq": {"TP53", "MYC", "SOX2", "CDK2"},
        ...     "CRISPR": {"TP53", "MYC", "RB1", "CDK2"},
        ... }
        >>> res = plt.upset(assays)
        >>> spec_json = res.to_json()
        >>> assert '"axes"' in spec_json
        """
        return self.fig.to_json()

    def __repr__(self) -> str:
        return (
            f"UpSetResult(n_sets={len(self.set_names)}, "
            f"n_intersections={len(self.intersections)})"
        )


def _is_df(obj: object) -> bool:
    return _is_pandas_dataframe(obj) or _is_polars_dataframe(obj)


def _to_float_1d(val: object, name: str = "values") -> np.ndarray:
    return _common_to_float_1d(val, name=name, allow_none_empty=True)


def _to_str_list(val: object) -> list[str]:
    obj = unwrap_container(val, unwrap_pint=True)
    if isinstance(obj, (str, bytes)):
        items = [obj]
    else:
        try:
            items = column_to_list(obj)
        except TypeError:
            items = np.atleast_1d(np.asarray(obj)).ravel().tolist()
    out: list[str] = []
    for item in items:
        if is_missing(item):
            out.append("")
        elif isinstance(item, bytes):
            out.append(item.decode("utf-8", errors="replace"))
        else:
            out.append(str(item))
    return out


def _to_float_2d_or_1d(val: Any, name: str = "matrix") -> np.ndarray:
    obj = unwrap_container(val, unwrap_pint=True)
    if hasattr(obj, "to_numpy") and callable(obj.to_numpy) and _is_df(obj):
        try:
            np_arr = np.asarray(obj.to_numpy())
        except TypeError:
            np_arr = np.asarray(obj.to_numpy(zero_copy_only=False))
    elif hasattr(obj, "values") and not isinstance(obj, Mapping):
        np_arr = np.asarray(obj.values)
    else:
        np_arr = np.asarray(obj)

    if np_arr.ndim not in (1, 2):
        raise ValueError(f"{name} must be a 1D or 2D array, got {np_arr.ndim}D")
    if np_arr.size == 0:
        return np.empty(np_arr.shape, dtype=np.float64)
    if np.issubdtype(np_arr.dtype, np.number) or np_arr.dtype == np.bool_:
        return np.ascontiguousarray(np_arr, dtype=np.float64)

    flat = np_arr.ravel().tolist()
    cleaned = np.empty(len(flat), dtype=np.float64)
    for idx, item in enumerate(flat):
        if is_missing(item):
            cleaned[idx] = np.nan
        else:
            try:
                cleaned[idx] = float(item)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"{name}: non-numeric entry {item!r} at flat index {idx}"
                ) from exc
    return np.ascontiguousarray(cleaned.reshape(np_arr.shape), dtype=np.float64)


def _resolve_cmap(
    ax: Axes, cmap: ColormapLike, cmap_kw: Mapping[str, object] | None = None
) -> str:
    reg_fn = getattr(ax, "_register_cmap", None)
    if callable(reg_fn):
        return str(reg_fn(cmap, cmap_kw=dict(cmap_kw) if cmap_kw else None))
    return resolve_cmap_name(cmap) or "Viridis"


def _normalize_strand(strand: str | int) -> str:
    if isinstance(strand, (int, np.integer)) and not isinstance(strand, bool):
        val = int(strand)
        return "+" if val > 0 else ("-" if val < 0 else ".")
    return str(strand)


def _is_polars_string_dtype(dtype: object) -> bool:
    s = str(dtype).lower()
    return any(tok in s for tok in ("str", "utf8", "categorical", "enum"))
