"""Core aesthetic mapping, column extraction, and ggplot entrypoint for Grammar+."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any
from ._typing import ArrayLike, DataContainer

import numpy as np

from . import data as _data
from ._grammar import Grammar, _normalize_col_array

_VALID_AES_FIELDS = frozenset(
    {
        "x",
        "y",
        "color",
        "colour",
        "fill",
        "hue",
        "size",
        "shape",
        "alpha",
        "group",
        "ymin",
        "ymax",
        "label",
    }
)


def _extract_columns_dict(
    data: ArrayLike | DataContainer,
) -> dict[str, np.ndarray | list[Any]]:
    """Extract columnar data as a `{name: array_or_list}` mapping across all supported backends."""
    if data is None:
        return {}
    raw = _data.unwrap_data(data)

    if _data._is_duckdb_relation(raw):
        fetched = raw.fetchnumpy()
        return {str(k): _normalize_col_array(v) for k, v in fetched.items()}

    if _data._is_polars_dataframe(raw):
        return {
            str(name): _normalize_col_array(raw.get_column(name))
            for name in raw.columns
        }

    if _data._is_pyarrow_table(raw):
        return {
            str(name): _normalize_col_array(_data._get_column(raw, name))
            for name in raw.column_names
        }

    if _data._is_pandas_dataframe(raw):
        return {str(col): _normalize_col_array(raw[col]) for col in raw.columns}

    if _data._is_xarray_dataset(raw):
        out: dict[str, Any] = {}
        for k in list(raw.data_vars.keys()) + list(raw.coords.keys()):
            arr = np.asarray(raw[k].values)
            if arr.ndim == 1:
                out[str(k)] = _normalize_col_array(arr)
        return out

    if isinstance(raw, Mapping):
        return {str(k): _normalize_col_array(v) for k, v in raw.items()}

    if callable(getattr(raw, "__arrow_c_stream__", None)):
        try:
            import pyarrow as pa

            tbl = pa.table(raw)
        except (ImportError, TypeError, ValueError):
            tbl = None
        if tbl is not None:
            return {
                str(name): _normalize_col_array(_data._get_column(tbl, name))
                for name in tbl.column_names
            }

    raise TypeError(
        f"Unsupported tabular data type {type(data).__name__!r}; expected a pandas DataFrame, "
        "Polars DataFrame, PyArrow Table, DuckDB relation, xarray Dataset, or dict of arrays"
    )


def _column_to_float_array(col: Any) -> np.ndarray:
    """Convert a normalized column to float64 with non-numeric/missing entries as NaN."""
    if isinstance(col, np.ndarray) and col.dtype.kind in ("f", "i", "u", "b"):
        return np.asarray(col, dtype=np.float64)
    vals: list[float] = []
    for item in col:
        if item is None:
            vals.append(float("nan"))
        else:
            try:
                vals.append(float(item))
            except (TypeError, ValueError):
                vals.append(float("nan"))
    return np.asarray(vals, dtype=np.float64)


def _column_to_categories(col: Any) -> list[str | None]:
    """Convert a normalized column to string category labels preserving missing entries as None."""
    seq = col.tolist() if isinstance(col, np.ndarray) else list(col)
    out: list[str | None] = []
    for item in seq:
        if item is None or (isinstance(item, float) and math.isnan(item)):
            out.append(None)
        else:
            out.append(str(item))
    return out


def _coerce_mapping(mapping: Aes | Mapping[str, Any] | None) -> Aes | None:
    if mapping is None:
        return None
    if isinstance(mapping, Aes):
        return mapping
    if isinstance(mapping, Mapping):
        return aes(**dict(mapping))
    raise TypeError(
        f"mapping must be an aes(...) object or dict of aesthetic mappings, got {type(mapping).__name__!r}"
    )


def _resolve_fixed_color(
    color: str | None = None,
    colour: str | None = None,
    fill: str | None = None,
    *,
    fill_primary: bool = False,
) -> tuple[str | None, str | None]:
    """Resolve ggplot2 `color`/`colour`/`fill` style kwargs into `(primary_color, edgecolor)`."""
    stroke = color if color is not None else colour
    if fill_primary:
        if fill is not None:
            return str(fill), (str(stroke) if stroke is not None else None)
        return (str(stroke) if stroke is not None else None), None
    eff = stroke if stroke is not None else fill
    return (str(eff) if eff is not None else None), None


def _compute_gaussian_kde(
    values: np.ndarray,
    *,
    bw_adjust: float = 1.0,
    n_points: int = 200,
    x_min: float | None = None,
    x_max: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute a 1D Gaussian kernel density estimate using Silverman's rule of thumb."""
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return np.array([], dtype=np.float64), np.array([], dtype=np.float64)
    if finite.size == 1:
        v = float(finite[0])
        grid = np.linspace(v - 1.0, v + 1.0, max(int(n_points), 16))
        bw = max(0.25 * float(bw_adjust), 1e-6)
        u = (grid - v) / bw
        dens = np.exp(-0.5 * u * u) / (bw * math.sqrt(2.0 * math.pi))
        return grid, dens

    std = float(np.std(finite, ddof=1))
    q75, q25 = np.percentile(finite, [75.0, 25.0])
    iqr = float(q75 - q25)
    sigma = min(std, iqr / 1.34) if iqr > 0.0 and std > 0.0 else (std or iqr or 1.0)
    bw = 0.9 * sigma * (finite.size ** (-0.2)) * max(float(bw_adjust), 1e-3)
    if not math.isfinite(bw) or bw <= 0.0:
        bw = 1.0

    lo = float(np.min(finite)) if x_min is None else float(x_min)
    hi = float(np.max(finite)) if x_max is None else float(x_max)
    pad = 3.0 * bw
    grid = np.linspace(lo - pad, hi + pad, max(int(n_points), 16))

    # Vectorized Gaussian kernel evaluation in chunks to keep memory bounded on large arrays.
    dens = np.zeros_like(grid)
    chunk_size = 2048
    inv_bw = 1.0 / bw
    norm_const = 1.0 / (finite.size * bw * math.sqrt(2.0 * math.pi))
    for start in range(0, finite.size, chunk_size):
        chunk = finite[start : start + chunk_size]
        diff = (grid[:, None] - chunk[None, :]) * inv_bw
        dens += np.sum(np.exp(-0.5 * diff * diff), axis=1)
    dens *= norm_const
    return grid, dens


class GrammarComponent:
    """Base class for immutable additive ``+`` Grammar of Graphics components.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> x = np.linspace(0.0, 6.0, 40)
    >>> layer = plt.geom_line(color="#2563eb")
    >>> assert isinstance(layer, plt.GrammarComponent)
    >>> fig = (plt.ggplot({"x": x, "y": np.sin(x)}, plt.aes("x", "y")) + layer).render()
    >>> assert len(fig.to_svg()) > 0
    """

    def _apply_to(self, plot: Grammar) -> Grammar:
        raise NotImplementedError


@dataclass(frozen=True)
class Aes(GrammarComponent):
    """Immutable aesthetic mapping returned by :func:`aes`.

    Maps column names to visual channels (``x``, ``y``, ``color``, ``fill``, ``size``,
    ``shape``, ``alpha``, ``group``, ``ymin``, ``ymax``, ``label``). Can be passed to
    ``ggplot(data, aes(...))``, to individual ``geom_*(aes(...))`` layers, or
    added directly via ``ggplot(data) + aes(...)``.

    Parameters
    ----------
    x : str, optional
        Column name mapped to horizontal position.
    y : str, optional
        Column name mapped to vertical position.
    color : str, optional
        Column name mapped to stroke/fill color.
    fill : str, optional
        Column name mapped to area/bar fill color.
    size : str, optional
        Column name mapped to marker area.
    shape : str, optional
        Column name mapped to marker symbol.
    alpha : str or float, optional
        Column name or constant opacity in ``[0, 1]`` mapped to transparency.
    group : str, optional
        Column name grouping observations into distinct paths.
    ymin : str, optional
        Lower bound column name for ribbon layers.
    ymax : str, optional
        Upper bound column name for ribbon layers.
    label : str, optional
        Column name mapped to point text annotations.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> x = np.linspace(0.0, 5.0, 40)
    >>> mapping = plt.aes(x="time", y="flux", color="run")
    >>> assert mapping.to_dict()["x"] == "time"
    >>> data = {"time": np.concatenate([x, x]), "flux": np.concatenate([np.exp(-x), np.exp(-0.5 * x)]), "run": ["A"] * 40 + ["B"] * 40}
    >>> fig = (plt.ggplot(data, mapping) + plt.geom_line()).render()
    >>> assert len(fig.to_svg()) > 0
    """

    x: str | None = None
    y: str | None = None
    color: str | None = None
    fill: str | None = None
    size: str | None = None
    shape: str | None = None
    alpha: str | float | None = None
    group: str | None = None
    ymin: str | None = None
    ymax: str | None = None
    label: str | None = None

    def to_grammar_aes(self) -> dict[str, str]:
        """Convert this mapping into the Rust ``plotato-grammar`` ``Aes`` dictionary.

        Returns
        -------
        dict of str to str
            Mapping of native Rust grammar aesthetic channels to column names.

        Examples
        --------
        >>> import plotato as plt
        >>> mapping = plt.aes(x="dose", y="response", color="strain")
        >>> spec = mapping.to_grammar_aes()
        >>> assert spec == {"x": "dose", "y": "response", "color": "strain"}
        """
        out: dict[str, str] = {}
        if self.x is not None:
            out["x"] = str(self.x)
        if self.y is not None:
            out["y"] = str(self.y)
        eff_color = self.color if self.color is not None else self.fill
        if eff_color is not None:
            out["color"] = str(eff_color)
        if self.size is not None:
            out["size"] = str(self.size)
        if self.shape is not None:
            out["shape"] = str(self.shape)
        if self.group is not None:
            out["group"] = str(self.group)
        if self.ymin is not None:
            out["ymin"] = str(self.ymin)
        if self.ymax is not None:
            out["ymax"] = str(self.ymax)
        if self.label is not None:
            out["label"] = str(self.label)
        return out

    def to_dict(self) -> dict[str, Any]:
        """Return all non-None aesthetic mappings as a plain dictionary.

        Returns
        -------
        dict of str to Any
            Dictionary of configured aesthetic fields and their bound values.

        Examples
        --------
        >>> import plotato as plt
        >>> mapping = plt.aes(x="time", y="voltage", alpha=0.8)
        >>> d = mapping.to_dict()
        >>> assert d["x"] == "time" and d["alpha"] == 0.8
        """
        fields = (
            "x",
            "y",
            "color",
            "fill",
            "size",
            "shape",
            "alpha",
            "group",
            "ymin",
            "ymax",
            "label",
        )
        return {
            name: getattr(self, name)
            for name in fields
            if getattr(self, name) is not None
        }

    def _apply_to(self, plot: Grammar) -> Grammar:
        out = plot._clone()
        out._spec["aes"].update(self.to_grammar_aes())
        if isinstance(self.alpha, (int, float)) and not isinstance(self.alpha, bool):
            out._default_alpha = float(self.alpha)
        return out


def aes(
    x: str | None = None,
    y: str | None = None,
    *,
    color: str | None = None,
    colour: str | None = None,
    fill: str | None = None,
    hue: str | None = None,
    size: str | None = None,
    shape: str | None = None,
    alpha: str | float | None = None,
    group: str | None = None,
    ymin: str | None = None,
    ymax: str | None = None,
    label: str | None = None,
) -> Aes:
    """Create an immutable aesthetic mapping for :func:`ggplot` and ``geom_*`` layers.

    Parameters
    ----------
    x : str, optional
        Column name mapped to horizontal position.
    y : str, optional
        Column name mapped to vertical position.
    color : str, optional
        Column name mapped to stroke or fill color.
    colour : str, optional
        British-spelling alias for ``color``.
    fill : str, optional
        Column name mapped to fill color on area, bar, box, and violin marks.
    hue : str, optional
        Seaborn-style alias for ``color``.
    size : str, optional
        Column name mapped to marker area.
    shape : str, optional
        Column name mapped to marker symbol.
    alpha : str or float, optional
        Column name or constant opacity in ``[0, 1]``.
    group : str, optional
        Column name grouping observations into distinct curves.
    ymin : str, optional
        Lower bound column name for ribbon layers.
    ymax : str, optional
        Upper bound column name for ribbon layers.
    label : str, optional
        Column name mapped to point text annotations.

    Returns
    -------
    Aes
        Immutable aesthetic mapping composable with :func:`ggplot` and ``geom_*``.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> t = np.linspace(0.0, 10.0, 60)
    >>> data = {"t": t, "y": np.sin(t)}
    >>> fig = (plt.ggplot(data, plt.aes(x="t", y="y")) + plt.geom_line(color="#2563eb")).render()
    >>> assert len(fig.to_svg()) > 0
    """
    eff_color = color if color is not None else (colour if colour is not None else hue)
    return Aes(
        x=str(x) if x is not None else None,
        y=str(y) if y is not None else None,
        color=str(eff_color) if eff_color is not None else None,
        fill=str(fill) if fill is not None else None,
        size=str(size) if size is not None else None,
        shape=str(shape) if shape is not None else None,
        alpha=alpha,
        group=str(group) if group is not None else None,
        ymin=str(ymin) if ymin is not None else None,
        ymax=str(ymax) if ymax is not None else None,
        label=str(label) if label is not None else None,
    )


def ggplot(
    data: ArrayLike | DataContainer | None = None,
    mapping: Aes | Mapping[str, Any] | None = None,
    **aes_kwargs: Any,
) -> Grammar:
    """Create an immutable Plotato :class:`Grammar` object supporting additive ``+`` composition.

    Accepts pandas DataFrames, Polars DataFrames, PyArrow Tables, DuckDB relations,
    Narwhals frames, xarray Datasets, and dicts of arrays, compiling directly down
    to Plotato's zero-copy pure-Rust Arrow Grammar (``plotato-grammar``).

    Parameters
    ----------
    data : Mapping, pandas.DataFrame, polars.DataFrame, pyarrow.Table, duckdb relation, or xarray.Dataset, optional
        Columnar tabular data source converted zero-copy to Arrow for Rust compilation.
    mapping : Aes or Mapping, optional
        Plot-level aesthetic mapping created via :func:`aes`.
    **aes_kwargs : Any
        Optional shorthand aesthetic mappings (e.g. ``x="t", y="y", color="grp"``).

    Returns
    -------
    Grammar
        Immutable declarative plot object supporting ``+ geom_*()``, ``+ facet_*()``,
        ``+ labs(...)``, ``+ lims(...)``, ``+ scale_*()``, ``+ theme_plotato(...)``,
        ``.render()``, ``.save(...)``, and Jupyter SVG/PNG display.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> rng = np.random.default_rng(14)
    >>> dose = np.linspace(0.5, 10.0, 50)
    >>> data = {
    ...     "dose": dose,
    ...     "response": 100.0 * dose / (3.0 + dose) + rng.normal(0.0, 3.0, size=50),
    ... }
    >>> p = (
    ...     plt.ggplot(data, plt.aes(x="dose", y="response"))
    ...     + plt.geom_point(color="#2563eb", alpha=0.8)
    ...     + plt.geom_smooth(method="loess", color="#dc2626")
    ...     + plt.labs(xlabel="Dose ($c$, uM)", ylabel="Response ($R$, %)")
    ... )
    >>> fig = p.render()
    >>> assert len(fig.to_svg()) > 0
    """
    unknown = set(aes_kwargs) - _VALID_AES_FIELDS
    if unknown:
        raise TypeError(
            f"ggplot() got unexpected aesthetic keyword(s): {', '.join(sorted(unknown))}"
        )

    plot = Grammar(data)
    if mapping is not None:
        plot = plot + _coerce_mapping(mapping)
    if aes_kwargs:
        plot = plot + aes(**aes_kwargs)
    return plot
