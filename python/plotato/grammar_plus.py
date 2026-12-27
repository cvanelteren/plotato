"""Immutable ggplot2 / plotnine-style additive `+` Grammar of Graphics for Plotato.

Compiles additive layer, facet, scale, label, and theme compositions directly
onto Plotato's zero-copy pure-Rust Arrow Grammar engine (`plotato-grammar`).

Examples
--------
>>> import numpy as np
>>> import plotato as plt
>>> t = np.tile(np.linspace(0.0, 5.0, 20), 2)
>>> df = {"t": t, "y": np.sin(t) + np.repeat([0.0, 0.4], 20), "grp": np.repeat(["A", "B"], 20), "panel": np.repeat(["Run 1", "Run 2"], 20)}
>>> p = (
...     plt.ggplot(df, plt.aes(x="t", y="y", color="grp"))
...     + plt.geom_line()
...     + plt.geom_point(alpha=0.85)
...     + plt.facet_wrap("panel")
...     + plt.labs(title="Additive Plotato Grammar", x="Time ($t$)", y="Signal ($y$)")
... )
>>> fig = p.render()
>>> assert len(fig.to_svg()) > 0
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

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


def _extract_columns_dict(data: Any) -> dict[str, np.ndarray | list[Any]]:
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
    data: Any = None,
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


@dataclass(frozen=True)
class GeomLayer(GrammarComponent):
    """Immutable geometric mark layer added to a :func:`ggplot` via ``+``.

    Parameters
    ----------
    kind : str
        Geometric mark identifier (``"point"``, ``"line"``, ``"bar"``, ``"col"``,
        ``"area"``, ``"ribbon"``, ``"histogram"``, ``"density"``, ``"boxplot"``,
        ``"violin"``, ``"smooth"``, ``"hline"``, ``"vline"``).
    params : dict of str to Any, optional
        Fixed styling and statistical parameters for this layer.
    mapping : Aes, optional
        Optional per-layer aesthetic mapping overrides.
    label : str, optional
        Optional legend label for ungrouped layers.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> x = np.linspace(0.0, 5.0, 40)
    >>> layer = plt.geom_point(size=24.0, alpha=0.8, color="#2563eb")
    >>> assert isinstance(layer, plt.GeomLayer) and layer.kind == "point"
    >>> fig = (plt.ggplot({"x": x, "y": np.sin(x)}, plt.aes("x", "y")) + layer).render()
    >>> assert len(fig.to_svg()) > 0
    """

    kind: str
    params: dict[str, Any] = field(default_factory=dict)
    mapping: Aes | None = None
    label: str | None = None

    def _apply_to(self, plot: Grammar) -> Grammar:
        layer_aes = self.mapping.to_grammar_aes() if self.mapping is not None else None
        params = dict(self.params)

        # Apply plot-level numeric aes(alpha=...) default if layer did not specify alpha.
        if (
            params.get("alpha") is None
            and getattr(plot, "_default_alpha", None) is not None
        ):
            params["alpha"] = plot._default_alpha

        if self.kind == "point":
            return plot.geom_point(
                size=params.get("size"),
                marker=params.get("marker"),
                alpha=params.get("alpha"),
                color=params.get("color"),
                edgecolor=params.get("edgecolor"),
                aes=layer_aes,
                label=self.label,
            )

        if self.kind == "line":
            return plot.geom_line(
                linewidth=params.get("linewidth"),
                linestyle=params.get("linestyle"),
                marker=params.get("marker"),
                alpha=params.get("alpha"),
                color=params.get("color"),
                sort_x=bool(params.get("sort_x", True)),
                aes=layer_aes,
                label=self.label,
            )

        if self.kind in ("bar", "col"):
            return plot.geom_bar(
                width=params.get("width"),
                position=str(params.get("position", "identity")),
                horizontal=bool(params.get("horizontal", False)),
                alpha=params.get("alpha"),
                color=params.get("color"),
                edgecolor=params.get("edgecolor"),
                aes=layer_aes,
                label=self.label,
            )

        if self.kind == "area":
            return plot.geom_area(
                position=str(params.get("position", "identity")),
                alpha=params.get("alpha"),
                color=params.get("color"),
                outline=bool(params.get("outline", True)),
                aes=layer_aes,
                label=self.label,
            )

        if self.kind == "ribbon":
            return plot.geom_ribbon(
                alpha=params.get("alpha"),
                color=params.get("color"),
                edgecolor=params.get("edgecolor"),
                aes=layer_aes,
                label=self.label,
            )

        if self.kind == "histogram":
            bins = int(params.get("bins", 0))
            binwidth = params.get("binwidth")
            if bins == 0 and binwidth is not None:
                bw_f = float(binwidth)
                if not math.isfinite(bw_f) or bw_f <= 0.0:
                    raise ValueError(
                        f"binwidth must be finite and > 0, got {binwidth!r}"
                    )
                x_col_name = (
                    (layer_aes or {}).get("x")
                    or plot._spec["aes"].get("x")
                    or (layer_aes or {}).get("y")
                    or plot._spec["aes"].get("y")
                )
                if x_col_name is not None and plot._data is not None:
                    cols = _extract_columns_dict(plot._data)
                    if x_col_name in cols:
                        vals = _column_to_float_array(cols[x_col_name])
                        finite = vals[np.isfinite(vals)]
                        if finite.size >= 2:
                            span = float(np.max(finite) - np.min(finite))
                            if span > 0.0:
                                bins = max(1, math.ceil(span / bw_f))
            return plot.geom_hist(
                bins=bins,
                density=bool(params.get("density", False)),
                cumulative=bool(params.get("cumulative", False)),
                alpha=params.get("alpha"),
                color=params.get("color"),
                edgecolor=params.get("edgecolor"),
                aes=layer_aes,
                label=self.label,
            )

        if self.kind == "density":
            out = plot._clone()
            out._density_layers.append(
                {
                    "bw_adjust": float(params.get("bw_adjust", 1.0)),
                    "n_points": int(params.get("n_points", 200)),
                    "alpha": params.get("alpha", 0.35),
                    "color": params.get("color"),
                    "outline": bool(params.get("outline", True)),
                    "linewidth": params.get("linewidth"),
                    "aes": layer_aes,
                    "label": self.label,
                }
            )
            return out

        if self.kind == "boxplot":
            return plot.geom_box(
                width=params.get("width"),
                show_fliers=bool(params.get("show_fliers", True)),
                show_means=bool(params.get("show_means", False)),
                alpha=params.get("alpha"),
                color=params.get("color"),
                aes=layer_aes,
                label=self.label,
            )

        if self.kind == "violin":
            return plot.geom_violin(
                width=params.get("width"),
                show_box=bool(params.get("show_box", True)),
                show_median=bool(params.get("show_median", True)),
                alpha=params.get("alpha"),
                color=params.get("color"),
                aes=layer_aes,
                label=self.label,
            )

        if self.kind == "smooth":
            return plot.geom_smooth(
                method=str(params.get("method", "ols")),
                span=float(params.get("span", 0.75)),
                window=int(params.get("window", 5)),
                se=bool(params.get("se", True)),
                linewidth=params.get("linewidth"),
                alpha=params.get("alpha"),
                color=params.get("color"),
                aes=layer_aes,
                label=self.label,
            )

        if self.kind == "hline":
            out = plot
            for yv in params["yintercepts"]:
                out = out.geom_hline(
                    float(yv),
                    color=params.get("color"),
                    linewidth=params.get("linewidth"),
                    linestyle=params.get("linestyle"),
                    alpha=params.get("alpha"),
                    label=self.label,
                )
            return out

        if self.kind == "vline":
            out = plot
            for xv in params["xintercepts"]:
                out = out.geom_vline(
                    float(xv),
                    color=params.get("color"),
                    linewidth=params.get("linewidth"),
                    linestyle=params.get("linestyle"),
                    alpha=params.get("alpha"),
                    label=self.label,
                )
            return out

        raise ValueError(f"Unsupported geom layer kind {self.kind!r}")


def geom_point(
    mapping: Aes | Mapping[str, Any] | None = None,
    *,
    size: float | None = None,
    marker: str | None = None,
    shape: str | None = None,
    alpha: float | None = None,
    color: str | None = None,
    colour: str | None = None,
    fill: str | None = None,
    edgecolor: str | None = None,
    label: str | None = None,
) -> GeomLayer:
    """Create an additive scatter/point layer for `ggplot(...) + geom_point(...)`.

    Parameters
    ----------
    mapping : Aes or Mapping, optional
        Optional per-layer aesthetic overrides.
    size : float, optional
        Fixed marker area in square points.
    marker, shape : str, optional
        Fixed marker symbol (e.g. `"o"`, `"s"`, `"^"`, `"D"`).
    alpha : float, optional
        Marker opacity in `[0, 1]`.
    color, colour, fill : str, optional
        Fixed marker color.
    edgecolor : str, optional
        Marker outline color.
    label : str, optional
        Optional legend label for ungrouped layers.

    Returns
    -------
    GeomLayer
        Immutable layer object composable via ``+``.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> rng = np.random.default_rng(1)
    >>> x = rng.normal(0.0, 1.0, 60)
    >>> data = {"x": x, "y": 1.4 * x + rng.normal(0.0, 0.5, 60)}
    >>> fig = (plt.ggplot(data, plt.aes("x", "y")) + plt.geom_point(size=22.0, alpha=0.8, color="#2563eb")).render()
    >>> assert len(fig.to_svg()) > 0
    """
    eff_color, _ = _resolve_fixed_color(color=color, colour=colour, fill=fill)
    eff_marker = marker if marker is not None else shape
    return GeomLayer(
        kind="point",
        params={
            "size": size,
            "marker": eff_marker,
            "alpha": alpha,
            "color": eff_color,
            "edgecolor": edgecolor,
        },
        mapping=_coerce_mapping(mapping),
        label=label,
    )


def geom_line(
    mapping: Aes | Mapping[str, Any] | None = None,
    *,
    linewidth: float | None = None,
    size: float | None = None,
    linestyle: str | None = None,
    linetype: str | None = None,
    marker: str | None = None,
    alpha: float | None = None,
    color: str | None = None,
    colour: str | None = None,
    sort_x: bool = True,
    label: str | None = None,
) -> GeomLayer:
    """Create an additive line layer for `ggplot(...) + geom_line(...)`.

    Parameters
    ----------
    mapping : Aes or Mapping, optional
        Optional per-layer aesthetic overrides.
    linewidth, size : float, optional
        Line stroke width in points.
    linestyle, linetype : str, optional
        Line dash style (`"-"`, `"--"`, `":"`, `"-."`, `"dashed"`, `"dotted"`).
    marker : str, optional
        Optional vertex marker symbol.
    alpha : float, optional
        Line opacity in `[0, 1]`.
    color, colour : str, optional
        Fixed line color.
    sort_x : bool, default True
        Sort observations by `x` before connecting segments (ggplot2 convention).
    label : str, optional
        Optional legend label for ungrouped layers.

    Returns
    -------
    GeomLayer
        Immutable layer object composable via ``+``.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> t = np.linspace(0.0, 8.0, 80)
    >>> data = {"t": t, "y": np.exp(-0.25 * t) * np.cos(2.0 * t)}
    >>> fig = (plt.ggplot(data, plt.aes("t", "y")) + plt.geom_line(linewidth=1.8, color="#0f766e")).render()
    >>> assert len(fig.to_svg()) > 0
    """
    eff_color, _ = _resolve_fixed_color(color=color, colour=colour)
    eff_lw = linewidth if linewidth is not None else size
    eff_ls = linestyle if linestyle is not None else linetype
    return GeomLayer(
        kind="line",
        params={
            "linewidth": eff_lw,
            "linestyle": eff_ls,
            "marker": marker,
            "alpha": alpha,
            "color": eff_color,
            "sort_x": bool(sort_x),
        },
        mapping=_coerce_mapping(mapping),
        label=label,
    )


def geom_bar(
    mapping: Aes | Mapping[str, Any] | None = None,
    *,
    width: float | None = None,
    position: str = "identity",
    horizontal: bool = False,
    alpha: float | None = None,
    color: str | None = None,
    colour: str | None = None,
    fill: str | None = None,
    edgecolor: str | None = None,
    label: str | None = None,
) -> GeomLayer:
    """Create an additive bar layer (counts by `x`, or sums `y` when `y` is mapped).

    Parameters
    ----------
    mapping : Aes or Mapping, optional
        Optional per-layer aesthetic overrides.
    width : float, optional
        Bar width in axis units.
    position : {"identity", "dodge", "stack"}, default "identity"
        Position adjustment for grouped bars.
    horizontal : bool, default False
        Draw horizontal bars when `True`.
    alpha : float, optional
        Bar fill opacity in `[0, 1]`.
    fill, color, colour : str, optional
        Bar fill color (when `fill` is supplied alongside `color`, `color` sets the edge).
    edgecolor : str, optional
        Bar outline color.
    label : str, optional
        Optional legend label for ungrouped layers.

    Returns
    -------
    GeomLayer
        Immutable layer object composable via ``+``.

    Examples
    --------
    >>> import plotato as plt
    >>> data = {"assay": ["RNA", "RNA", "RNA", "ATAC", "ATAC", "ChIP", "ChIP", "ChIP", "ChIP"]}
    >>> fig = (plt.ggplot(data, plt.aes(x="assay")) + plt.geom_bar(fill="#2563eb", alpha=0.85)).render()
    >>> assert len(fig.to_svg()) > 0
    """
    eff_color, auto_edge = _resolve_fixed_color(
        color=color, colour=colour, fill=fill, fill_primary=True
    )
    eff_edge = edgecolor if edgecolor is not None else auto_edge
    return GeomLayer(
        kind="bar",
        params={
            "width": width,
            "position": str(position).strip().lower(),
            "horizontal": bool(horizontal),
            "alpha": alpha,
            "color": eff_color,
            "edgecolor": eff_edge,
        },
        mapping=_coerce_mapping(mapping),
        label=label,
    )


def geom_col(
    mapping: Aes | Mapping[str, Any] | None = None,
    *,
    width: float | None = None,
    position: str = "identity",
    horizontal: bool = False,
    alpha: float | None = None,
    color: str | None = None,
    colour: str | None = None,
    fill: str | None = None,
    edgecolor: str | None = None,
    label: str | None = None,
) -> GeomLayer:
    """Create an additive column bar layer whose bar heights come directly from `y`.

    Parameters
    ----------
    mapping : Aes or Mapping, optional
        Optional per-layer aesthetic overrides.
    width : float, optional
        Column width in axis units.
    position : {"identity", "dodge", "stack"}, default "identity"
        Position adjustment for grouped columns.
    horizontal : bool, default False
        Draw horizontal bars when `True`.
    alpha : float, optional
        Fill opacity in `[0, 1]`.
    fill, color, colour : str, optional
        Fill color (when `fill` is supplied alongside `color`, `color` sets the outline).
    edgecolor : str, optional
        Bar outline color.
    label : str, optional
        Optional legend label for ungrouped layers.

    Returns
    -------
    GeomLayer
        Immutable layer object composable via ``+``.

    Examples
    --------
    >>> import plotato as plt
    >>> data = {"cohort": ["Ctrl", "Low", "Mid", "High"], "yield": [12.4, 18.1, 24.6, 29.0]}
    >>> fig = (plt.ggplot(data, plt.aes(x="cohort", y="yield")) + plt.geom_col(fill="#0f766e")).render()
    >>> assert len(fig.to_svg()) > 0
    """
    eff_color, auto_edge = _resolve_fixed_color(
        color=color, colour=colour, fill=fill, fill_primary=True
    )
    eff_edge = edgecolor if edgecolor is not None else auto_edge
    return GeomLayer(
        kind="col",
        params={
            "width": width,
            "position": str(position).strip().lower(),
            "horizontal": bool(horizontal),
            "alpha": alpha,
            "color": eff_color,
            "edgecolor": eff_edge,
        },
        mapping=_coerce_mapping(mapping),
        label=label,
    )


def geom_area(
    mapping: Aes | Mapping[str, Any] | None = None,
    *,
    position: str = "identity",
    alpha: float | None = None,
    color: str | None = None,
    colour: str | None = None,
    fill: str | None = None,
    outline: bool = True,
    label: str | None = None,
) -> GeomLayer:
    """Create an additive filled area layer for `ggplot(...) + geom_area(...)`.

    Parameters
    ----------
    mapping : Aes or Mapping, optional
        Optional per-layer aesthetic overrides.
    position : {"identity", "stack"}, default "identity"
        Whether grouped areas overlap (`"identity"`) or stack (`"stack"`).
    alpha : float, optional
        Fill opacity in `[0, 1]`.
    fill, color, colour : str, optional
        Fixed area fill color.
    outline : bool, default True
        Draw a crisp top curve outline above the shaded region.
    label : str, optional
        Optional legend label for ungrouped layers.

    Returns
    -------
    GeomLayer
        Immutable layer object composable via ``+``.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> t = np.linspace(0.0, 10.0, 80)
    >>> data = {"t": t, "power": np.exp(-0.2 * t) * (1.0 + 0.3 * np.sin(t))}
    >>> fig = (plt.ggplot(data, plt.aes("t", "power")) + plt.geom_area(fill="#2563eb", alpha=0.35)).render()
    >>> assert len(fig.to_svg()) > 0
    """
    eff_color, _ = _resolve_fixed_color(
        color=color, colour=colour, fill=fill, fill_primary=True
    )
    return GeomLayer(
        kind="area",
        params={
            "position": str(position).strip().lower(),
            "alpha": alpha,
            "color": eff_color,
            "outline": bool(outline),
        },
        mapping=_coerce_mapping(mapping),
        label=label,
    )


def geom_ribbon(
    mapping: Aes | Mapping[str, Any] | None = None,
    *,
    alpha: float | None = None,
    color: str | None = None,
    colour: str | None = None,
    fill: str | None = None,
    edgecolor: str | None = None,
    label: str | None = None,
) -> GeomLayer:
    """Create an additive shaded ribbon layer spanning `ymin` to `ymax`.

    Parameters
    ----------
    mapping : Aes or Mapping, optional
        Optional per-layer aesthetic overrides (e.g. `aes(ymin="lo", ymax="hi")`).
    alpha : float, optional
        Ribbon fill opacity in `[0, 1]`.
    fill, color, colour : str, optional
        Ribbon fill color.
    edgecolor : str, optional
        Ribbon boundary outline color.
    label : str, optional
        Optional legend label for ungrouped layers.

    Returns
    -------
    GeomLayer
        Immutable layer object composable via ``+``.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> x = np.linspace(0.0, 6.0, 60)
    >>> mu = np.sin(x)
    >>> data = {"x": x, "y": mu, "lo": mu - 0.25, "hi": mu + 0.25}
    >>> fig = (plt.ggplot(data, plt.aes("x", "y", ymin="lo", ymax="hi")) + plt.geom_ribbon(fill="#2563eb", alpha=0.25) + plt.geom_line(color="#2563eb")).render()
    >>> assert len(fig.to_svg()) > 0
    """
    eff_color, auto_edge = _resolve_fixed_color(
        color=color, colour=colour, fill=fill, fill_primary=True
    )
    eff_edge = edgecolor if edgecolor is not None else auto_edge
    return GeomLayer(
        kind="ribbon",
        params={
            "alpha": alpha,
            "color": eff_color,
            "edgecolor": eff_edge,
        },
        mapping=_coerce_mapping(mapping),
        label=label,
    )


def geom_histogram(
    mapping: Aes | Mapping[str, Any] | None = None,
    *,
    bins: int = 0,
    binwidth: float | None = None,
    density: bool = False,
    cumulative: bool = False,
    alpha: float | None = None,
    color: str | None = None,
    colour: str | None = None,
    fill: str | None = None,
    edgecolor: str | None = None,
    label: str | None = None,
) -> GeomLayer:
    """Create an additive histogram layer (`bins=0` selects auto bins).

    Parameters
    ----------
    mapping : Aes or Mapping, optional
        Optional per-layer aesthetic overrides.
    bins : int, default 0
        Number of histogram bins (`0` uses Freedman-Diaconis / Sturges auto binning).
    binwidth : float, optional
        Explicit bin width in data units (used when `bins=0`).
    density : bool, default False
        Normalize histogram area to integrate to 1.
    cumulative : bool, default False
        Plot cumulative counts or cumulative density.
    alpha : float, optional
        Bar fill opacity in `[0, 1]`.
    fill, color, colour : str, optional
        Histogram fill color.
    edgecolor : str, optional
        Bar outline color.
    label : str, optional
        Optional legend label for ungrouped layers.

    Returns
    -------
    GeomLayer
        Immutable layer object composable via ``+``.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> rng = np.random.default_rng(3)
    >>> data = {"residuals": rng.normal(0.0, 1.2, 200)}
    >>> fig = (plt.ggplot(data, plt.aes(x="residuals")) + plt.geom_histogram(bins=20, fill="#0f766e", alpha=0.8)).render()
    >>> assert len(fig.to_svg()) > 0
    """
    eff_color, auto_edge = _resolve_fixed_color(
        color=color, colour=colour, fill=fill, fill_primary=True
    )
    eff_edge = edgecolor if edgecolor is not None else auto_edge
    return GeomLayer(
        kind="histogram",
        params={
            "bins": int(bins),
            "binwidth": binwidth,
            "density": bool(density),
            "cumulative": bool(cumulative),
            "alpha": alpha,
            "color": eff_color,
            "edgecolor": eff_edge,
        },
        mapping=_coerce_mapping(mapping),
        label=label,
    )


def geom_density(
    mapping: Aes | Mapping[str, Any] | None = None,
    *,
    bw_adjust: float = 1.0,
    adjust: float | None = None,
    n_points: int = 200,
    alpha: float | None = 0.35,
    color: str | None = None,
    colour: str | None = None,
    fill: str | None = None,
    outline: bool = True,
    linewidth: float | None = None,
    label: str | None = None,
) -> GeomLayer:
    """Create an additive Gaussian kernel density estimate (KDE) layer.

    Computes Silverman-bandwidth KDE curves per facet panel and color group and
    compiles them cleanly through Plotato's pure-Rust Grammar engine.

    Parameters
    ----------
    mapping : Aes or Mapping, optional
        Optional per-layer aesthetic overrides.
    bw_adjust, adjust : float, default 1.0
        Bandwidth multiplier applied to Silverman's rule of thumb.
    n_points : int, default 200
        Number of evaluation points along the smooth density curve.
    alpha : float, default 0.35
        Shaded density fill opacity in `[0, 1]`.
    fill, color, colour : str, optional
        Fixed density fill/line color.
    outline : bool, default True
        Draw a crisp outline curve along the KDE ridge.
    linewidth : float, optional
        Stroke width for the KDE outline curve.
    label : str, optional
        Optional legend label for ungrouped layers.

    Returns
    -------
    GeomLayer
        Immutable layer object composable via ``+``.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> rng = np.random.default_rng(5)
    >>> data = {"score": rng.normal(2.0, 0.8, 160)}
    >>> fig = (plt.ggplot(data, plt.aes(x="score")) + plt.geom_density(fill="#7c3aed", alpha=0.35)).render()
    >>> assert len(fig.to_svg()) > 0
    """
    eff_adjust = float(adjust) if adjust is not None else float(bw_adjust)
    eff_color, _ = _resolve_fixed_color(
        color=color, colour=colour, fill=fill, fill_primary=True
    )
    return GeomLayer(
        kind="density",
        params={
            "bw_adjust": eff_adjust,
            "n_points": int(n_points),
            "alpha": alpha,
            "color": eff_color,
            "outline": bool(outline),
            "linewidth": linewidth,
        },
        mapping=_coerce_mapping(mapping),
        label=label,
    )


def geom_boxplot(
    mapping: Aes | Mapping[str, Any] | None = None,
    *,
    width: float | None = None,
    show_fliers: bool = True,
    outliers: bool | None = None,
    show_means: bool = False,
    alpha: float | None = None,
    color: str | None = None,
    colour: str | None = None,
    fill: str | None = None,
    label: str | None = None,
) -> GeomLayer:
    """Create an additive boxplot layer (supports grouped hue dodging automatically).

    Parameters
    ----------
    mapping : Aes or Mapping, optional
        Optional per-layer aesthetic overrides.
    width : float, optional
        Box width in category units.
    show_fliers, outliers : bool, default True
        Display outlier flier markers beyond the whiskers.
    show_means : bool, default False
        Overlay group mean markers inside each box.
    alpha : float, optional
        Box fill opacity in `[0, 1]`.
    fill, color, colour : str, optional
        Fixed box fill color.
    label : str, optional
        Optional legend label for ungrouped layers.

    Returns
    -------
    GeomLayer
        Immutable layer object composable via ``+``.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> rng = np.random.default_rng(6)
    >>> data = {"arm": ["Ctrl"] * 30 + ["Drug"] * 30, "val": np.concatenate([rng.normal(5.0, 1.0, 30), rng.normal(7.2, 1.1, 30)])}
    >>> fig = (plt.ggplot(data, plt.aes("arm", "val")) + plt.geom_boxplot(fill="#2563eb", show_means=True)).render()
    >>> assert len(fig.to_svg()) > 0
    """
    eff_fliers = bool(outliers) if outliers is not None else bool(show_fliers)
    eff_color, _ = _resolve_fixed_color(
        color=color, colour=colour, fill=fill, fill_primary=True
    )
    return GeomLayer(
        kind="boxplot",
        params={
            "width": width,
            "show_fliers": eff_fliers,
            "show_means": bool(show_means),
            "alpha": alpha,
            "color": eff_color,
        },
        mapping=_coerce_mapping(mapping),
        label=label,
    )


def geom_violin(
    mapping: Aes | Mapping[str, Any] | None = None,
    *,
    width: float | None = None,
    show_box: bool = True,
    show_median: bool = True,
    alpha: float | None = None,
    color: str | None = None,
    colour: str | None = None,
    fill: str | None = None,
    label: str | None = None,
) -> GeomLayer:
    """Create an additive violin density distribution layer.

    Parameters
    ----------
    mapping : Aes or Mapping, optional
        Optional per-layer aesthetic overrides.
    width : float, optional
        Violin width in category units.
    show_box : bool, default True
        Draw an interior IQR box inside each violin.
    show_median : bool, default True
        Highlight the median inside each violin.
    alpha : float, optional
        Violin fill opacity in `[0, 1]`.
    fill, color, colour : str, optional
        Fixed violin fill color.
    label : str, optional
        Optional legend label for ungrouped layers.

    Returns
    -------
    GeomLayer
        Immutable layer object composable via ``+``.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> rng = np.random.default_rng(8)
    >>> data = {"group": ["WT"] * 40 + ["KO"] * 40, "expr": np.concatenate([rng.normal(4.0, 0.8, 40), rng.normal(6.1, 1.2, 40)])}
    >>> fig = (plt.ggplot(data, plt.aes("group", "expr")) + plt.geom_violin(fill="#0f766e", alpha=0.7)).render()
    >>> assert len(fig.to_svg()) > 0
    """
    eff_color, _ = _resolve_fixed_color(
        color=color, colour=colour, fill=fill, fill_primary=True
    )
    return GeomLayer(
        kind="violin",
        params={
            "width": width,
            "show_box": bool(show_box),
            "show_median": bool(show_median),
            "alpha": alpha,
            "color": eff_color,
        },
        mapping=_coerce_mapping(mapping),
        label=label,
    )


def geom_smooth(
    mapping: Aes | Mapping[str, Any] | None = None,
    *,
    method: str = "ols",
    span: float = 0.75,
    window: int = 5,
    se: bool = True,
    linewidth: float | None = None,
    alpha: float | None = None,
    color: str | None = None,
    colour: str | None = None,
    label: str | None = None,
) -> GeomLayer:
    """Create an additive statistical trend smoother layer (`"ols"`, `"loess"`, or `"rolling"`).

    Parameters
    ----------
    mapping : Aes or Mapping, optional
        Optional per-layer aesthetic overrides.
    method : {"ols", "lm", "loess", "rolling"}, default "ols"
        Smoothing estimator compiled natively in Rust.
    span : float, default 0.75
        Neighborhood fraction for LOESS smoothing.
    window : int, default 5
        Moving window size for rolling-mean smoothing.
    se : bool, default True
        Shade a 95% confidence band around the fitted curve.
    linewidth : float, optional
        Fitted line stroke width in points.
    alpha : float, optional
        Confidence-band opacity in `[0, 1]`.
    color, colour : str, optional
        Fixed smoother color.
    label : str, optional
        Optional legend label for ungrouped layers.

    Returns
    -------
    GeomLayer
        Immutable layer object composable via ``+``.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> rng = np.random.default_rng(9)
    >>> x = np.linspace(0.0, 10.0, 50)
    >>> data = {"x": x, "y": 0.6 * x + np.sin(x) + rng.normal(0.0, 0.4, 50)}
    >>> fig = (plt.ggplot(data, plt.aes("x", "y")) + plt.geom_point() + plt.geom_smooth(method="loess", span=0.6)).render()
    >>> assert len(fig.to_svg()) > 0
    """
    eff_color, _ = _resolve_fixed_color(color=color, colour=colour)
    return GeomLayer(
        kind="smooth",
        params={
            "method": method,
            "span": float(span),
            "window": int(window),
            "se": bool(se),
            "linewidth": linewidth,
            "alpha": alpha,
            "color": eff_color,
        },
        mapping=_coerce_mapping(mapping),
        label=label,
    )


def geom_hline(
    yintercept: float | Sequence[float],
    *,
    color: str | None = None,
    colour: str | None = None,
    linewidth: float | None = None,
    linestyle: str | None = None,
    linetype: str | None = None,
    alpha: float | None = None,
    label: str | None = None,
) -> GeomLayer:
    """Create an additive horizontal reference line layer at `yintercept`.

    Parameters
    ----------
    yintercept : float or sequence of float
        One or more y-axis reference positions.
    color, colour : str, optional
        Line color.
    linewidth : float, optional
        Line stroke width in points.
    linestyle, linetype : str, optional
        Dash style (defaults to dashed in Rust grammar).
    alpha : float, optional
        Line opacity in `[0, 1]`.
    label : str, optional
        Optional legend label.

    Returns
    -------
    GeomLayer
        Immutable layer object composable via ``+``.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> t = np.linspace(0.0, 8.0, 60)
    >>> data = {"t": t, "val": np.cos(t)}
    >>> fig = (plt.ggplot(data, plt.aes("t", "val")) + plt.geom_line() + plt.geom_hline(0.0, color="#dc2626", linestyle="--")).render()
    >>> assert len(fig.to_svg()) > 0
    """
    vals = (
        [float(v) for v in yintercept]
        if isinstance(yintercept, Sequence) and not isinstance(yintercept, (str, bytes))
        else [float(yintercept)]
    )
    eff_color, _ = _resolve_fixed_color(color=color, colour=colour)
    eff_ls = linestyle if linestyle is not None else linetype
    return GeomLayer(
        kind="hline",
        params={
            "yintercepts": vals,
            "color": eff_color,
            "linewidth": linewidth,
            "linestyle": eff_ls,
            "alpha": alpha,
        },
        label=label,
    )


def geom_vline(
    xintercept: float | Sequence[float],
    *,
    color: str | None = None,
    colour: str | None = None,
    linewidth: float | None = None,
    linestyle: str | None = None,
    linetype: str | None = None,
    alpha: float | None = None,
    label: str | None = None,
) -> GeomLayer:
    """Create an additive vertical reference line layer at `xintercept`.

    Parameters
    ----------
    xintercept : float or sequence of float
        One or more x-axis reference positions.
    color, colour : str, optional
        Line color.
    linewidth : float, optional
        Line stroke width in points.
    linestyle, linetype : str, optional
        Dash style (defaults to dashed in Rust grammar).
    alpha : float, optional
        Line opacity in `[0, 1]`.
    label : str, optional
        Optional legend label.

    Returns
    -------
    GeomLayer
        Immutable layer object composable via ``+``.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> t = np.linspace(0.0, 8.0, 60)
    >>> data = {"t": t, "val": np.sin(t)}
    >>> fig = (plt.ggplot(data, plt.aes("t", "val")) + plt.geom_line() + plt.geom_vline(np.pi, color="#dc2626", linestyle="--")).render()
    >>> assert len(fig.to_svg()) > 0
    """
    vals = (
        [float(v) for v in xintercept]
        if isinstance(xintercept, Sequence) and not isinstance(xintercept, (str, bytes))
        else [float(xintercept)]
    )
    eff_color, _ = _resolve_fixed_color(color=color, colour=colour)
    eff_ls = linestyle if linestyle is not None else linetype
    return GeomLayer(
        kind="vline",
        params={
            "xintercepts": vals,
            "color": eff_color,
            "linewidth": linewidth,
            "linestyle": eff_ls,
            "alpha": alpha,
        },
        label=label,
    )


@dataclass(frozen=True)
class FacetWrap(GrammarComponent):
    """Immutable 1D wrapped faceting component for `ggplot(...) + facet_wrap(...)`."""

    by: str
    ncol: int | None = None
    scales: str = "fixed"
    order: tuple[str, ...] | None = None

    def _apply_to(self, plot: Grammar) -> Grammar:
        return plot.facet_wrap(
            self.by,
            ncol=self.ncol,
            scales=self.scales,
            order=self.order,
        )


def facet_wrap(
    facets: str,
    *,
    ncol: int | None = None,
    scales: str = "fixed",
    order: Sequence[Any] | None = None,
) -> FacetWrap:
    """Wrap 1D facet panels across `ncol` columns.

    Accepts either a bare column name (e.g. `"panel"`) or ggplot2 formula
    syntax (e.g. `"~panel"`).

    Parameters
    ----------
    facets : str
        Column name to facet by (leading `~` is stripped automatically).
    ncol : int, optional
        Number of panel columns.
    scales : {"fixed", "free", "free_x", "free_y"}, default "fixed"
        Axis sharing behavior across panels.
    order : sequence, optional
        Explicit panel ordering.

    Returns
    -------
    FacetWrap
        Immutable faceting component composable via ``+``.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> x = np.linspace(0.0, 5.0, 30)
    >>> data = {"x": np.tile(x, 3), "y": np.concatenate([np.sin(x), np.cos(x), np.exp(-0.4 * x)]), "mode": ["A"] * 30 + ["B"] * 30 + ["C"] * 30}
    >>> fig = (plt.ggplot(data, plt.aes("x", "y")) + plt.geom_line() + plt.facet_wrap("mode", ncol=2)).render()
    >>> assert len(fig.to_svg()) > 0
    """
    col = str(facets).strip()
    if col.startswith("~"):
        col = col[1:].strip()
    if not col:
        raise ValueError("facet_wrap() requires a non-empty column name")
    return FacetWrap(
        by=col,
        ncol=int(ncol) if ncol is not None else None,
        scales=str(scales).strip().lower(),
        order=tuple(str(v) for v in order) if order is not None else None,
    )


@dataclass(frozen=True)
class FacetGrid(GrammarComponent):
    """Immutable 2D grid faceting component for `ggplot(...) + facet_grid(...)`."""

    rows: str | None = None
    cols: str | None = None
    share_x: bool = True
    share_y: bool = True
    row_order: tuple[str, ...] | None = None
    col_order: tuple[str, ...] | None = None
    margin_titles: bool | None = None

    def _apply_to(self, plot: Grammar) -> Grammar:
        return plot.facet_grid(
            rows=self.rows,
            cols=self.cols,
            share_x=self.share_x,
            share_y=self.share_y,
            row_order=self.row_order,
            col_order=self.col_order,
            margin_titles=self.margin_titles,
        )


def facet_grid(
    rows: str | None = None,
    cols: str | None = None,
    *,
    scales: str = "fixed",
    share_x: bool | None = None,
    share_y: bool | None = None,
    row_order: Sequence[Any] | None = None,
    col_order: Sequence[Any] | None = None,
    margin_titles: bool | None = None,
) -> FacetGrid:
    """Arrange panels in a 2D matrix conditioned on `rows` and/or `cols`.

    Supports both keyword/positional column names (`facet_grid("dose", "cohort")`)
    and ggplot2 formula strings (`facet_grid("dose ~ cohort")`, `facet_grid(". ~ cohort")`).

    Parameters
    ----------
    rows : str, optional
        Row faceting column name or `"row_col ~ col_col"` formula string.
    cols : str, optional
        Column faceting column name.
    scales : {"fixed", "free", "free_x", "free_y"}, default "fixed"
        Axis sharing preset when `share_x`/`share_y` are omitted.
    share_x, share_y : bool, optional
        Explicit axis sharing flags overriding `scales`.
    row_order, col_order : sequence, optional
        Explicit row or column facet level ordering.
    margin_titles : bool, optional
        Place facet strip labels on the outer top/right margins.

    Returns
    -------
    FacetGrid
        Immutable grid faceting component composable via ``+``.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> x = np.linspace(0.0, 4.0, 20)
    >>> data = {
    ...     "x": np.tile(x, 4),
    ...     "y": np.concatenate([x, 2 * x, x ** 2, np.sqrt(x)]),
    ...     "dose": ["Low"] * 40 + ["High"] * 40,
    ...     "cohort": (["Ctrl"] * 20 + ["Drug"] * 20) * 2,
    ... }
    >>> fig = (plt.ggplot(data, plt.aes("x", "y")) + plt.geom_line() + plt.facet_grid("dose ~ cohort")).render()
    >>> assert len(fig.to_svg()) > 0
    """
    eff_rows = rows
    eff_cols = cols
    if isinstance(rows, str) and "~" in rows and cols is None:
        lhs, rhs = rows.split("~", 1)
        lhs_s = lhs.strip()
        rhs_s = rhs.strip()
        eff_rows = None if lhs_s in ("", ".") else lhs_s
        eff_cols = None if rhs_s in ("", ".") else rhs_s

    sc = str(scales).strip().lower()
    if sc not in ("fixed", "free", "free_x", "free_y"):
        raise ValueError(
            f"Unknown facet_grid scales {scales!r}; expected 'fixed', 'free', 'free_x', or 'free_y'"
        )
    sx = (sc in ("fixed", "free_y")) if share_x is None else bool(share_x)
    sy = (sc in ("fixed", "free_x")) if share_y is None else bool(share_y)
    return FacetGrid(
        rows=str(eff_rows) if eff_rows is not None else None,
        cols=str(eff_cols) if eff_cols is not None else None,
        share_x=sx,
        share_y=sy,
        row_order=tuple(str(v) for v in row_order) if row_order is not None else None,
        col_order=tuple(str(v) for v in col_order) if col_order is not None else None,
        margin_titles=margin_titles,
    )


@dataclass(frozen=True)
class Labs(GrammarComponent):
    """Immutable label configuration component for `ggplot(...) + labs(...)`."""

    title: str | None = None
    xlabel: str | None = None
    ylabel: str | None = None
    color: str | None = None
    shape: str | None = None

    def _apply_to(self, plot: Grammar) -> Grammar:
        return plot.labs(
            title=self.title,
            xlabel=self.xlabel,
            ylabel=self.ylabel,
            color=self.color,
            shape=self.shape,
        )


def labs(
    *,
    title: str | None = None,
    x: str | None = None,
    y: str | None = None,
    xlabel: str | None = None,
    ylabel: str | None = None,
    color: str | None = None,
    colour: str | None = None,
    fill: str | None = None,
    shape: str | None = None,
) -> Labs:
    """Configure figure title, axis labels, and legend/colorbar titles.

    Parameters
    ----------
    title : str, optional
        Figure suptitle.
    x, xlabel : str, optional
        Horizontal axis label.
    y, ylabel : str, optional
        Vertical axis label.
    color, colour, fill : str, optional
        Color legend or colorbar title.
    shape : str, optional
        Shape legend title.

    Returns
    -------
    Labs
        Immutable labels component composable via ``+``.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> t = np.linspace(0.0, 6.0, 50)
    >>> data = {"t": t, "v": np.exp(-0.4 * t)}
    >>> fig = (plt.ggplot(data, plt.aes("t", "v")) + plt.geom_line() + plt.labs(title="Decay", x="Time ($t$, s)", y="Voltage ($V$)")).render()
    >>> assert len(fig.to_svg()) > 0
    """
    eff_x = x if x is not None else xlabel
    eff_y = y if y is not None else ylabel
    eff_c = color if color is not None else (colour if colour is not None else fill)
    return Labs(
        title=str(title) if title is not None else None,
        xlabel=str(eff_x) if eff_x is not None else None,
        ylabel=str(eff_y) if eff_y is not None else None,
        color=str(eff_c) if eff_c is not None else None,
        shape=str(shape) if shape is not None else None,
    )


@dataclass(frozen=True)
class Lims(GrammarComponent):
    """Immutable axis limit component for `ggplot(...) + lims(...)`."""

    xlim: tuple[float, float] | None = None
    ylim: tuple[float, float] | None = None

    def _apply_to(self, plot: Grammar) -> Grammar:
        return plot.lims(x=self.xlim, y=self.ylim)


def _validate_lim_pair(
    pair: Sequence[float] | None, name: str
) -> tuple[float, float] | None:
    if pair is None:
        return None
    vals = [float(v) for v in pair]
    if len(vals) != 2 or not all(math.isfinite(v) for v in vals):
        raise ValueError(
            f"{name} must be a 2-tuple of finite numbers (min, max), got {pair!r}"
        )
    return (vals[0], vals[1])


def lims(
    *,
    x: Sequence[float] | None = None,
    y: Sequence[float] | None = None,
    xlim: Sequence[float] | None = None,
    ylim: Sequence[float] | None = None,
) -> Lims:
    """Set explicit x-axis and/or y-axis limits for `ggplot(...) + lims(...)`.

    Parameters
    ----------
    x, xlim : tuple of (float, float), optional
        Lower and upper horizontal axis limits.
    y, ylim : tuple of (float, float), optional
        Lower and upper vertical axis limits.

    Returns
    -------
    Lims
        Immutable axis-limits component composable via ``+``.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> t = np.linspace(0.0, 10.0, 60)
    >>> data = {"t": t, "y": np.sin(t)}
    >>> fig = (plt.ggplot(data, plt.aes("t", "y")) + plt.geom_line() + plt.lims(x=(0.0, 6.0), y=(-1.2, 1.2))).render()
    >>> assert len(fig.to_svg()) > 0
    """
    eff_x = _validate_lim_pair(x if x is not None else xlim, "x")
    eff_y = _validate_lim_pair(y if y is not None else ylim, "y")
    return Lims(xlim=eff_x, ylim=eff_y)


@dataclass(frozen=True)
class ScaleAxis(GrammarComponent):
    """Immutable x- or y-axis scale component."""

    axis: str
    kind: str = "linear"
    base: float = 10.0
    linthresh: float = 1.0
    linscale: float = 1.0
    linear_width: float = 1.0
    limits: tuple[float, float] | None = None

    def _apply_to(self, plot: Grammar) -> Grammar:
        if self.axis == "x":
            return plot.scale_x(
                self.kind,
                base=self.base,
                linthresh=self.linthresh,
                linscale=self.linscale,
                linear_width=self.linear_width,
                limits=self.limits,
            )
        return plot.scale_y(
            self.kind,
            base=self.base,
            linthresh=self.linthresh,
            linscale=self.linscale,
            linear_width=self.linear_width,
            limits=self.limits,
        )


def scale_x_log10(
    *,
    base: float = 10.0,
    limits: Sequence[float] | None = None,
) -> ScaleAxis:
    """Configure a base-10 logarithmic x-axis scale for `ggplot(...) + scale_x_log10()`.

    Parameters
    ----------
    base : float, default 10.0
        Logarithm base.
    limits : tuple of (float, float), optional
        Optional x-axis limits.

    Returns
    -------
    ScaleAxis
        Immutable x-scale component composable via ``+``.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> freq = np.geomspace(1.0, 1e4, 60)
    >>> data = {"freq": freq, "gain": 1.0 / np.sqrt(1.0 + (freq / 100.0) ** 2)}
    >>> fig = (plt.ggplot(data, plt.aes("freq", "gain")) + plt.geom_line() + plt.scale_x_log10()).render()
    >>> assert len(fig.to_svg()) > 0
    """
    return ScaleAxis(
        axis="x",
        kind="log",
        base=float(base),
        limits=_validate_lim_pair(limits, "limits"),
    )


def scale_y_log10(
    *,
    base: float = 10.0,
    limits: Sequence[float] | None = None,
) -> ScaleAxis:
    """Configure a base-10 logarithmic y-axis scale for `ggplot(...) + scale_y_log10()`.

    Parameters
    ----------
    base : float, default 10.0
        Logarithm base.
    limits : tuple of (float, float), optional
        Optional y-axis limits.

    Returns
    -------
    ScaleAxis
        Immutable y-scale component composable via ``+``.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> t = np.linspace(0.0, 10.0, 60)
    >>> data = {"t": t, "counts": 1e4 * np.exp(-0.5 * t)}
    >>> fig = (plt.ggplot(data, plt.aes("t", "counts")) + plt.geom_line() + plt.scale_y_log10()).render()
    >>> assert len(fig.to_svg()) > 0
    """
    return ScaleAxis(
        axis="y",
        kind="log",
        base=float(base),
        limits=_validate_lim_pair(limits, "limits"),
    )


@dataclass(frozen=True)
class ScaleColorCmap(GrammarComponent):
    """Immutable color palette / colormap scale component."""

    palette: str | None = None
    colors: tuple[str, ...] | None = None
    order: tuple[str, ...] | None = None
    limits: tuple[float, float] | None = None
    discrete: bool | None = None

    def _apply_to(self, plot: Grammar) -> Grammar:
        return plot.scale_color(
            palette=self.palette,
            colors=self.colors,
            order=self.order,
            limits=self.limits,
            discrete=self.discrete,
        )


def scale_color_cmap(
    cmap: str | None = None,
    *,
    palette: str | None = None,
    colors: Sequence[str] | None = None,
    order: Sequence[Any] | None = None,
    limits: Sequence[float] | None = None,
    discrete: bool | None = None,
) -> ScaleColorCmap:
    """Configure a Plotato colormap or palette scale for `ggplot(...) + scale_color_cmap(...)`.

    Parameters
    ----------
    cmap : str, optional
        Named Plotato colormap or color cycle (e.g. `"Viridis"`, `"wada_terra"`, `"okabe_ito"`).
    palette : str, optional
        Alias for `cmap`.
    colors : sequence of str, optional
        Explicit list of hex/CSS colors for categorical levels.
    order : sequence, optional
        Explicit categorical level ordering.
    limits : tuple of (float, float), optional
        Explicit `(vmin, vmax)` bounds for continuous color scales.
    discrete : bool, optional
        Force discrete or continuous color interpretation.

    Returns
    -------
    ScaleColorCmap
        Immutable color-scale component composable via ``+``.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> x = np.linspace(0.0, 5.0, 40)
    >>> data = {"x": np.concatenate([x, x]), "y": np.concatenate([np.sin(x), np.cos(x)]), "grp": ["A"] * 40 + ["B"] * 40}
    >>> fig = (plt.ggplot(data, plt.aes("x", "y", color="grp")) + plt.geom_line() + plt.scale_color_cmap("okabe_ito")).render()
    >>> assert len(fig.to_svg()) > 0
    """
    eff_pal = cmap if cmap is not None else palette
    return ScaleColorCmap(
        palette=str(eff_pal) if eff_pal is not None else None,
        colors=tuple(str(c) for c in colors) if colors is not None else None,
        order=tuple(str(v) for v in order) if order is not None else None,
        limits=_validate_lim_pair(limits, "limits"),
        discrete=discrete,
    )


@dataclass(frozen=True)
class ThemePlotato(GrammarComponent):
    """Immutable Plotato theme and layout component."""

    name: str | None = None
    grid: bool | None = None
    figsize: tuple[float, float] | None = None
    refwidth: float | None = None
    aspect: float | None = None
    dpi: float | None = None
    legend_loc: str | None = None
    show_legend: bool | None = None
    abc: str | None = None

    def _apply_to(self, plot: Grammar) -> Grammar:
        return plot.theme(
            self.name,
            grid=self.grid,
            figsize=self.figsize,
            refwidth=self.refwidth,
            aspect=self.aspect,
            dpi=self.dpi,
            legend_loc=self.legend_loc,
            show_legend=self.show_legend,
            abc=self.abc,
        )


def theme_plotato(
    name: str | None = None,
    *,
    grid: bool | None = None,
    figsize: tuple[float, float] | None = None,
    refwidth: float | None = None,
    aspect: float | None = None,
    dpi: float | None = None,
    legend_loc: str | None = None,
    legend_position: str | None = None,
    show_legend: bool | None = None,
    abc: str | None = None,
) -> ThemePlotato:
    """Configure Plotato theme, layout sizing, legend placement, and panel lettering.

    Parameters
    ----------
    name : {"ultraplot", "publication", "nature", "dark"}, optional
        Built-in Plotato theme preset.
    grid : bool, optional
        Enable or disable panel gridlines.
    figsize : tuple of (float, float), optional
        Explicit figure `(width, height)` in inches.
    refwidth : float, optional
        Reference panel width in inches.
    aspect : float, optional
        Reference panel width/height aspect ratio.
    dpi : float, optional
        Output raster DPI.
    legend_loc, legend_position : str, optional
        Legend placement (`"right"`, `"bottom"`, `"top"`, `"left"`, or `"none"` to hide).
    show_legend : bool, optional
        Explicitly show or hide unified figure legends and colorbars.
    abc : str, optional
        Automatic panel lettering format (e.g. `"(a)"`, `"A."`).

    Returns
    -------
    ThemePlotato
        Immutable theme component composable via ``+``.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> x = np.linspace(0.0, 6.0, 50)
    >>> data = {"x": x, "y": np.sin(x) * np.exp(-0.2 * x)}
    >>> fig = (plt.ggplot(data, plt.aes("x", "y")) + plt.geom_line() + plt.theme_plotato("publication", grid=True)).render()
    >>> assert len(fig.to_svg()) > 0
    """
    eff_loc = legend_loc
    eff_show = show_legend
    if legend_position is not None:
        lp = str(legend_position).strip().lower()
        if lp == "none":
            eff_show = False
        else:
            eff_loc = lp
    eff_size = (float(figsize[0]), float(figsize[1])) if figsize is not None else None
    return ThemePlotato(
        name=str(name) if name is not None else None,
        grid=grid,
        figsize=eff_size,
        refwidth=float(refwidth) if refwidth is not None else None,
        aspect=float(aspect) if aspect is not None else None,
        dpi=float(dpi) if dpi is not None else None,
        legend_loc=eff_loc,
        show_legend=eff_show,
        abc=str(abc) if abc is not None else None,
    )


def _compile_density_only_grammar(
    plot: Grammar,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Compile pure `geom_density` (plus optional hline/vline) into a native Rust `Area` spec + table."""
    cols = _extract_columns_dict(plot._data)
    spec = plot.to_spec_dict()
    base_aes = spec["aes"]
    facet = spec["facet"]

    # Determine facet columns so each panel gets its own KDE curve.
    facet_cols: list[str] = []
    if facet.get("kind") == "wrap" and facet.get("by"):
        facet_cols.append(str(facet["by"]))
    elif facet.get("kind") == "grid":
        if facet.get("rows"):
            facet_cols.append(str(facet["rows"]))
        if facet.get("cols"):
            facet_cols.append(str(facet["cols"]))

    first_dl = plot._density_layers[0]
    first_aes = {**base_aes, **(first_dl.get("aes") or {})}
    x_col = first_aes.get("x")
    if not x_col:
        raise ValueError("geom_density() requires an `x` aesthetic mapping")
    if x_col not in cols:
        raise KeyError(f"Column {x_col!r} not found in data")

    color_col = first_aes.get("color")
    group_col = first_aes.get("group")

    x_vals_all = _column_to_float_array(cols[x_col])
    finite_all = x_vals_all[np.isfinite(x_vals_all)]
    global_min = float(np.min(finite_all)) if finite_all.size > 0 else 0.0
    global_max = float(np.max(finite_all)) if finite_all.size > 0 else 1.0

    n_rows = len(x_vals_all)
    facet_arrays = {
        fc: _column_to_categories(cols[fc]) for fc in facet_cols if fc in cols
    }
    color_cats = (
        _column_to_categories(cols[color_col])
        if color_col and color_col in cols
        else None
    )
    group_cats = (
        _column_to_categories(cols[group_col])
        if group_col and group_col in cols
        else None
    )

    out_x: list[float] = []
    out_y: list[float] = []
    out_facets: dict[str, list[str]] = {fc: [] for fc in facet_arrays}
    out_color: list[str] = []
    out_group: list[str] = []

    # Partition row indices by (facet_values..., color_value, group_value) preserving first-seen order.
    buckets: dict[tuple[Any, ...], list[int]] = {}
    for idx in range(n_rows):
        if not math.isfinite(float(x_vals_all[idx])):
            continue
        f_key = tuple(facet_arrays[fc][idx] for fc in facet_arrays)
        if any(v is None for v in f_key):
            continue
        c_val = color_cats[idx] if color_cats is not None else None
        if color_cats is not None and c_val is None:
            continue
        g_val = group_cats[idx] if group_cats is not None else None
        key = (*f_key, c_val, g_val)
        buckets.setdefault(key, []).append(idx)

    for dl in plot._density_layers:
        bw_adjust = float(dl.get("bw_adjust", 1.0))
        n_points = int(dl.get("n_points", 200))
        for key, row_idxs in buckets.items():
            grp_vals = x_vals_all[row_idxs]
            gx, gy = _compute_gaussian_kde(
                grp_vals,
                bw_adjust=bw_adjust,
                n_points=n_points,
                x_min=global_min,
                x_max=global_max,
            )
            if gx.size == 0:
                continue
            out_x.extend(gx.tolist())
            out_y.extend(gy.tolist())
            for fi, fc in enumerate(facet_arrays):
                out_facets[fc].extend([str(key[fi])] * gx.size)
            if color_cats is not None:
                out_color.extend([str(key[len(facet_arrays)])] * gx.size)
            if group_cats is not None:
                out_group.extend([str(key[len(facet_arrays) + 1])] * gx.size)

    y_col_name = "__plotato_density__"
    kde_table: dict[str, Any] = {
        x_col: np.asarray(out_x, dtype=np.float64),
        y_col_name: np.asarray(out_y, dtype=np.float64),
    }
    for fc, vals in out_facets.items():
        kde_table[fc] = vals
    if color_col and color_cats is not None:
        kde_table[color_col] = out_color
    if group_col and group_cats is not None:
        kde_table[group_col] = out_group

    compiled_spec = plot.to_spec_dict()
    compiled_spec["aes"]["x"] = x_col
    compiled_spec["aes"]["y"] = y_col_name
    if color_col:
        compiled_spec["aes"]["color"] = color_col
    if "ylabel" not in compiled_spec["labels"]:
        compiled_spec["labels"]["ylabel"] = "Density"

    # Keep any existing h_line / v_line layers alongside the compiled area layer.
    existing_ref_layers = list(compiled_spec["layers"])
    compiled_spec["layers"] = [
        {
            k: v
            for k, v in {
                "geom": "area",
                "position": "identity",
                "alpha": first_dl.get("alpha", 0.35),
                "color": first_dl.get("color"),
                "outline": bool(first_dl.get("outline", True)),
                "label": first_dl.get("label"),
            }.items()
            if v is not None
        }
    ] + existing_ref_layers
    return compiled_spec, kde_table


def _overlay_density_layers(plot: Grammar, fig: Any) -> None:
    """Overlay `geom_density` KDE curves onto a compiled `Figure` containing other layers."""
    cols = _extract_columns_dict(plot._data)
    spec = plot.to_spec_dict()
    base_aes = spec["aes"]
    facet = spec["facet"]

    # Determine panel row index lists matching Rust's facet layout order.
    first_dl = plot._density_layers[0]
    first_aes = {**base_aes, **(first_dl.get("aes") or {})}
    x_col = first_aes.get("x")
    if not x_col or x_col not in cols:
        return
    x_vals_all = _column_to_float_array(cols[x_col])
    n_rows = len(x_vals_all)

    panel_rows_list: list[list[int]] = []
    if facet.get("kind") == "wrap" and facet.get("by") in cols:
        fcats = _column_to_categories(cols[facet["by"]])
        levels = list(
            facet.get("order") or dict.fromkeys(c for c in fcats if c is not None)
        )
        for lvl in levels:
            panel_rows_list.append([i for i, c in enumerate(fcats) if c == lvl])
    elif facet.get("kind") == "grid":
        rcol = facet.get("rows")
        ccol = facet.get("cols")
        rcats = _column_to_categories(cols[rcol]) if rcol and rcol in cols else None
        ccats = _column_to_categories(cols[ccol]) if ccol and ccol in cols else None
        r_levels = (
            list(
                facet.get("row_order")
                or dict.fromkeys(c for c in rcats if c is not None)
            )
            if rcats is not None
            else [None]
        )
        c_levels = (
            list(
                facet.get("col_order")
                or dict.fromkeys(c for c in ccats if c is not None)
            )
            if ccats is not None
            else [None]
        )
        for rl in r_levels:
            for cl in c_levels:
                idxs = [
                    i
                    for i in range(n_rows)
                    if (rcats is None or rcats[i] == rl)
                    and (ccats is None or ccats[i] == cl)
                ]
                panel_rows_list.append(idxs)
    else:
        panel_rows_list = [list(range(n_rows))]

    axes_list = list(fig.axes)
    for dl in plot._density_layers:
        eff_aes = {**base_aes, **(dl.get("aes") or {})}
        xc = eff_aes.get("x")
        if not xc or xc not in cols:
            continue
        x_vals = _column_to_float_array(cols[xc])
        color_col = eff_aes.get("color")
        c_cats = (
            _column_to_categories(cols[color_col])
            if color_col and color_col in cols
            else None
        )
        c_levels = (
            list(dict.fromkeys(c for c in c_cats if c is not None))
            if c_cats is not None
            else [None]
        )
        bw_adjust = float(dl.get("bw_adjust", 1.0))
        n_points = int(dl.get("n_points", 200))
        alpha = float(dl.get("alpha", 0.35)) if dl.get("alpha") is not None else 0.35
        fixed_color = dl.get("color")
        outline = bool(dl.get("outline", True))
        lw = float(dl.get("linewidth")) if dl.get("linewidth") is not None else 1.5

        for ax, p_rows in zip(axes_list, panel_rows_list):
            if not p_rows:
                continue
            for gi, lvl in enumerate(c_levels):
                idxs = (
                    p_rows
                    if lvl is None or c_cats is None
                    else [i for i in p_rows if c_cats[i] == lvl]
                )
                if not idxs:
                    continue
                gx, gy = _compute_gaussian_kde(
                    x_vals[idxs], bw_adjust=bw_adjust, n_points=n_points
                )
                if gx.size < 2:
                    continue
                col_kw = fixed_color if fixed_color is not None else f"C{gi}"
                ax.fill_between(gx, 0.0, gy, color=col_kw, alpha=alpha)
                if outline:
                    ax.plot(gx, gy, color=col_kw, linewidth=lw)


__all__ = [
    "Aes",
    "FacetGrid",
    "FacetWrap",
    "GeomLayer",
    "GrammarComponent",
    "Labs",
    "Lims",
    "ScaleAxis",
    "ScaleColorCmap",
    "ThemePlotato",
    "aes",
    "facet_grid",
    "facet_wrap",
    "geom_area",
    "geom_bar",
    "geom_boxplot",
    "geom_col",
    "geom_density",
    "geom_histogram",
    "geom_hline",
    "geom_line",
    "geom_point",
    "geom_ribbon",
    "geom_smooth",
    "geom_violin",
    "geom_vline",
    "ggplot",
    "labs",
    "lims",
    "scale_color_cmap",
    "scale_x_log10",
    "scale_y_log10",
    "theme_plotato",
]
