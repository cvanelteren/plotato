"""Rust-native Arrow declarative grammar of graphics (`Grammar` and `grammar`).

Compiles declarative specifications (aesthetics, geoms, facets, scales, and themes)
through Plotato's shared `plotato-grammar` Rust engine. Ingests PyArrow Tables,
Polars DataFrames, and DuckDB relations directly via the Apache Arrow C Stream
PyCapsule interface (`__arrow_c_stream__`), and also supports pandas DataFrames,
Narwhals containers, xarray Datasets, and dicts of arrays with zero extra dependencies.
"""

from __future__ import annotations

import copy
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from . import _plotato as _native
from . import data as _data
from .figure import Figure

__all__ = ["Grammar", "grammar"]


_unwrap_data = _data.unwrap_data


def _has_arrow_c_stream(obj: Any) -> bool:
    """Return True if `obj` exposes the Apache Arrow PyCapsule stream interface."""
    return callable(getattr(obj, "__arrow_c_stream__", None))


def _prepare_native_data(data: Any) -> Any:
    """Prepare `data` for `_native.compile_grammar_py`.

    Prefers direct zero-copy Arrow C Stream ingestion (`__arrow_c_stream__`) for
    PyArrow, Polars, and DuckDB objects; normalizes pandas DataFrames, dicts,
    and other tabular objects into a `{str: np.ndarray}` column dict.
    """
    if data is None:
        return None
    raw = _unwrap_data(data)

    # Direct Arrow C Stream fast path (PyArrow Table/RecordBatch, Polars, DuckDB).
    if _has_arrow_c_stream(raw) and not _data._is_pandas_dataframe(raw):
        return raw

    # DuckDB relation fallback if older version lacks __arrow_c_stream__.
    if _data._is_duckdb_relation(raw):
        if hasattr(raw, "arrow") and callable(raw.arrow):
            arrow_tbl = raw.arrow()
            if _has_arrow_c_stream(arrow_tbl):
                return arrow_tbl
        fetched = raw.fetchnumpy()
        return {str(k): _normalize_col_array(v) for k, v in fetched.items()}

    # Polars DataFrame fallback.
    if _data._is_polars_dataframe(raw):
        if hasattr(raw, "to_arrow") and callable(raw.to_arrow):
            arrow_tbl = raw.to_arrow()
            if _has_arrow_c_stream(arrow_tbl):
                return arrow_tbl
        return {
            str(name): _normalize_col_array(raw.get_column(name))
            for name in raw.columns
        }

    # PyArrow Table fallback.
    if _data._is_pyarrow_table(raw):
        return {
            str(name): _normalize_col_array(_data._get_column(raw, name))
            for name in raw.column_names
        }

    # pandas DataFrame: convert each column cleanly to a typed 1D NumPy array.
    if _data._is_pandas_dataframe(raw):
        cols: dict[str, Any] = {}
        for col_name in raw.columns:
            cols[str(col_name)] = _normalize_col_array(raw[col_name])
        return cols

    # xarray Dataset.
    if _data._is_xarray_dataset(raw):
        cols = {}
        for k in list(raw.data_vars.keys()) + list(raw.coords.keys()):
            arr = np.asarray(raw[k].values)
            if arr.ndim == 1:
                cols[str(k)] = _normalize_col_array(arr)
        return cols

    # Dict / Mapping of column name -> 1D array/sequence.
    if isinstance(raw, Mapping):
        return {str(k): _normalize_col_array(v) for k, v in raw.items()}

    raise TypeError(
        f"Unsupported tabular data type {type(data).__name__!r}; expected a pandas DataFrame, "
        "Polars DataFrame, PyArrow Table, DuckDB relation, xarray Dataset, or dict of arrays"
    )


def _normalize_col_array(col: Any) -> Any:
    """Normalize a 1D column into a NumPy array or Python list compatible with Rust extraction."""
    arr = _data._to_numpy_1d(col)
    if np.ma.isMaskedArray(arr):
        mask = np.ma.getmaskarray(arr)
        base = np.asarray(arr.data)
        if not np.any(mask):
            arr = base
        elif base.dtype.kind == "f":
            arr = np.where(mask, np.nan, base)
        else:
            out = base.astype(object)
            out[mask] = None
            return out.tolist()
    if arr.dtype.kind in ("M",):
        # Convert datetime64 to Unix seconds float64.
        nat = np.isnat(arr)
        sec = arr.astype("datetime64[us]").astype(np.int64).astype(np.float64) / 1e6
        if np.any(nat):
            sec = np.where(nat, np.nan, sec)
        return np.ascontiguousarray(sec, dtype=np.float64)
    if arr.dtype.kind in ("f", "i", "u", "b"):
        return np.ascontiguousarray(arr)
    if arr.dtype.kind in ("U", "S"):
        return arr.tolist()
    # Object / nullable extension arrays: replace pd.NA / NaN cleanly.
    out_list: list[Any] = []
    for item in arr.tolist():
        if item is None:
            out_list.append(None)
        elif type(item).__name__ in ("NAType", "NaTType"):
            out_list.append(None)
        elif isinstance(item, (float, np.floating)) and np.isnan(float(item)):
            out_list.append(None)
        else:
            out_list.append(item)
    return out_list


def _figure_from_handle(handle: Any) -> Figure:
    """Wrap a native Rust `FigureHandle` into a live Python `Figure`."""
    return Figure._from_handle(handle)


class Grammar:
    """Immutable fluent declarative grammar builder backed by Rust ``plotato-grammar``.

    Each builder method returns a new :class:`Grammar` copy, making it safe to branch
    specifications and share base templates across figures.

    Parameters
    ----------
    data : Mapping, pandas.DataFrame, polars.DataFrame, pyarrow.Table, duckdb relation, or xarray.Dataset
        Columnar tabular data source converted zero-copy to Arrow for Rust compilation.
    x : str, optional
        Column name mapped to the horizontal x-axis.
    y : str, optional
        Column name mapped to the vertical y-axis.
    color : str, optional
        Column name mapped to stroke/fill color (categorical palette or continuous colormap).
    hue : str, optional
        Seaborn-style alias for ``color``.
    size : str, optional
        Column name mapped to marker area.
    shape : str, optional
        Column name mapped to marker symbol.
    group : str, optional
        Column name partitioning observations into separate curves without changing color.
    ymin : str, optional
        Lower bound column name for ribbon layers.
    ymax : str, optional
        Upper bound column name for ribbon layers.
    label : str, optional
        Column name mapped to point text labels.
    _spec : dict of str to Any, optional
        Internal pre-built grammar specification dictionary used when cloning.
    _density_layers : list of dict, optional
        Internal deferred KDE density layers attached via :func:`plotato.geom_density`.
    _default_alpha : float, optional
        Internal plot-level default opacity inherited from ``aes(alpha=...)``.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> rng = np.random.default_rng(7)
    >>> x = np.linspace(0.0, 10.0, 60)
    >>> data = {
    ...     "time": np.concatenate([x, x]),
    ...     "signal": np.concatenate([np.sin(x) + 0.1 * rng.normal(size=60), np.cos(x) + 0.1 * rng.normal(size=60)]),
    ...     "channel": ["Alpha"] * 60 + ["Beta"] * 60,
    ... }
    >>> g = plt.Grammar(data, x="time", y="signal", color="channel").geom_line().labs(xlabel="Time ($t$, s)", ylabel="Signal ($V$)")
    >>> fig = g.render()
    >>> assert len(fig.to_svg()) > 0
    """

    def __init__(
        self,
        data: Any,
        x: str | None = None,
        y: str | None = None,
        *,
        color: str | None = None,
        hue: str | None = None,
        size: str | None = None,
        shape: str | None = None,
        group: str | None = None,
        ymin: str | None = None,
        ymax: str | None = None,
        label: str | None = None,
        _spec: dict[str, Any] | None = None,
        _density_layers: list[dict[str, Any]] | None = None,
        _default_alpha: float | None = None,
    ) -> None:
        self._data = data
        self._density_layers: list[dict[str, Any]] = (
            copy.deepcopy(_density_layers) if _density_layers is not None else []
        )
        self._default_alpha: float | None = _default_alpha
        if _spec is not None:
            self._spec: dict[str, Any] = _spec
        else:
            aes: dict[str, str] = {}
            if x is not None:
                aes["x"] = str(x)
            if y is not None:
                aes["y"] = str(y)
            eff_color = color if color is not None else hue
            if eff_color is not None:
                aes["color"] = str(eff_color)
            if size is not None:
                aes["size"] = str(size)
            if shape is not None:
                aes["shape"] = str(shape)
            if group is not None:
                aes["group"] = str(group)
            if ymin is not None:
                aes["ymin"] = str(ymin)
            if ymax is not None:
                aes["ymax"] = str(ymax)
            if label is not None:
                aes["label"] = str(label)
            self._spec = {
                "aes": aes,
                "layers": [],
                "facet": {"kind": "none"},
                "scales": {},
                "labels": {},
                "theme": {"show_legend": True},
            }

    def _clone(self) -> Grammar:
        return Grammar(
            self._data,
            _spec=copy.deepcopy(self._spec),
            _density_layers=self._density_layers,
            _default_alpha=self._default_alpha,
        )

    def __add__(self, other: Any) -> Grammar:
        """Return a new `Grammar` with an additive layer, facet, scale, label, or theme applied."""
        if hasattr(other, "_apply_to") and callable(other._apply_to):
            return other._apply_to(self)
        if isinstance(other, (list, tuple)) and all(
            hasattr(item, "_apply_to") and callable(item._apply_to) for item in other
        ):
            acc = self
            for item in other:
                acc = item._apply_to(acc)
            return acc
        return NotImplemented

    def aes(
        self,
        *,
        x: str | None = None,
        y: str | None = None,
        color: str | None = None,
        hue: str | None = None,
        size: str | None = None,
        shape: str | None = None,
        group: str | None = None,
        ymin: str | None = None,
        ymax: str | None = None,
        label: str | None = None,
    ) -> Grammar:
        """Return a copy with updated plot-level aesthetic mappings.

        Parameters
        ----------
        x : str, optional
            Column name mapped to horizontal position.
        y : str, optional
            Column name mapped to vertical position.
        color : str, optional
            Column name mapped to stroke/fill color.
        hue : str, optional
            Alias for ``color`` mapping a column to palette or colormap colors.
        size : str, optional
            Column name mapped to marker area.
        shape : str, optional
            Column name mapped to marker symbol.
        group : str, optional
            Column name grouping observations into distinct paths.
        ymin : str, optional
            Column name for lower ribbon bounds.
        ymax : str, optional
            Column name for upper ribbon bounds.
        label : str, optional
            Column name mapped to point text labels.

        Returns
        -------
        Grammar
            New immutable ``Grammar`` instance with merged aesthetic mappings.
        """
        out = self._clone()
        a = out._spec["aes"]
        if x is not None:
            a["x"] = str(x)
        if y is not None:
            a["y"] = str(y)
        eff_color = color if color is not None else hue
        if eff_color is not None:
            a["color"] = str(eff_color)
        if size is not None:
            a["size"] = str(size)
        if shape is not None:
            a["shape"] = str(shape)
        if group is not None:
            a["group"] = str(group)
        if ymin is not None:
            a["ymin"] = str(ymin)
        if ymax is not None:
            a["ymax"] = str(ymax)
        if label is not None:
            a["label"] = str(label)
        return out

    def _add_layer(
        self,
        layer: dict[str, Any],
        *,
        aes: dict[str, str] | None = None,
        label: str | None = None,
    ) -> Grammar:
        out = self._clone()
        cleaned = {k: v for k, v in layer.items() if v is not None}
        if aes:
            cleaned["aes"] = {str(k): str(v) for k, v in aes.items() if v is not None}
        if label is not None:
            cleaned["label"] = str(label)
        out._spec["layers"].append(cleaned)
        return out

    def geom_point(
        self,
        *,
        size: float | None = None,
        marker: str | None = None,
        alpha: float | None = None,
        color: str | None = None,
        edgecolor: str | None = None,
        aes: dict[str, str] | None = None,
        label: str | None = None,
    ) -> Grammar:
        """Add a scatter/point mark layer.

        Parameters
        ----------
        size : float, optional
            Fixed marker area in square points.
        marker : str, optional
            Fixed marker symbol (e.g. ``"o"``, ``"s"``, ``"^"``, ``"D"``).
        alpha : float, optional
            Marker opacity in ``[0, 1]``.
        color : str, optional
            Fixed CSS/hex marker color overriding plot-level color mapping.
        edgecolor : str, optional
            Marker border stroke color.
        aes : dict of str to str, optional
            Per-layer aesthetic mapping overrides (channel name to column name).
        label : str, optional
            Legend label for an ungrouped layer.

        Returns
        -------
        Grammar
            New immutable ``Grammar`` with the point layer appended.
        """
        return self._add_layer(
            {
                "geom": "point",
                "size": size,
                "marker": marker,
                "alpha": alpha,
                "color": color,
                "edgecolor": edgecolor,
            },
            aes=aes,
            label=label,
        )

    def geom_line(
        self,
        *,
        linewidth: float | None = None,
        linestyle: str | None = None,
        marker: str | None = None,
        alpha: float | None = None,
        color: str | None = None,
        sort_x: bool = False,
        aes: dict[str, str] | None = None,
        label: str | None = None,
    ) -> Grammar:
        """Add a line mark layer.

        Parameters
        ----------
        linewidth : float, optional
            Line stroke width in points.
        linestyle : str, optional
            Line dash pattern (``"-"``, ``"--"``, ``":"``, ``"-."``).
        marker : str, optional
            Optional vertex marker symbol drawn at each data point.
        alpha : float, optional
            Line opacity in ``[0, 1]``.
        color : str, optional
            Fixed CSS/hex line color.
        sort_x : bool, default False
            Sort rows by increasing ``x`` before connecting line segments.
        aes : dict of str to str, optional
            Per-layer aesthetic mapping overrides.
        label : str, optional
            Legend label for an ungrouped layer.

        Returns
        -------
        Grammar
            New immutable ``Grammar`` with the line layer appended.
        """
        return self._add_layer(
            {
                "geom": "line",
                "linewidth": linewidth,
                "linestyle": linestyle,
                "marker": marker,
                "alpha": alpha,
                "color": color,
                "sort_x": bool(sort_x),
            },
            aes=aes,
            label=label,
        )

    def geom_bar(
        self,
        *,
        width: float | None = None,
        position: str = "identity",
        horizontal: bool = False,
        alpha: float | None = None,
        color: str | None = None,
        edgecolor: str | None = None,
        aes: dict[str, str] | None = None,
        label: str | None = None,
    ) -> Grammar:
        """Add a bar mark layer.

        Parameters
        ----------
        width : float, optional
            Bar width in category/data units.
        position : {'identity', 'dodge', 'stack'}, default 'identity'
            Position adjustment for grouped bars.
        horizontal : bool, default False
            Draw horizontal bars when ``True``.
        alpha : float, optional
            Bar fill opacity in ``[0, 1]``.
        color : str, optional
            Fixed CSS/hex bar fill color.
        edgecolor : str, optional
            Bar outline color.
        aes : dict of str to str, optional
            Per-layer aesthetic mapping overrides.
        label : str, optional
            Legend label for an ungrouped layer.

        Returns
        -------
        Grammar
            New immutable ``Grammar`` with the bar layer appended.
        """
        return self._add_layer(
            {
                "geom": "bar",
                "width": width,
                "position": str(position).lower(),
                "horizontal": bool(horizontal),
                "alpha": alpha,
                "color": color,
                "edgecolor": edgecolor,
            },
            aes=aes,
            label=label,
        )

    def geom_area(
        self,
        *,
        position: str = "identity",
        alpha: float | None = None,
        color: str | None = None,
        outline: bool = True,
        aes: dict[str, str] | None = None,
        label: str | None = None,
    ) -> Grammar:
        """Add a filled area mark layer.

        Parameters
        ----------
        position : {'identity', 'stack'}, default 'identity'
            Whether grouped areas overlap (``"identity"``) or stack (``"stack"``).
        alpha : float, optional
            Area fill opacity in ``[0, 1]``.
        color : str, optional
            Fixed CSS/hex area fill color.
        outline : bool, default True
            Draw a crisp stroke outline along the upper boundary.
        aes : dict of str to str, optional
            Per-layer aesthetic mapping overrides.
        label : str, optional
            Legend label for an ungrouped layer.

        Returns
        -------
        Grammar
            New immutable ``Grammar`` with the area layer appended.
        """
        return self._add_layer(
            {
                "geom": "area",
                "position": str(position).lower(),
                "alpha": alpha,
                "color": color,
                "outline": bool(outline),
            },
            aes=aes,
            label=label,
        )

    def geom_ribbon(
        self,
        *,
        alpha: float | None = None,
        color: str | None = None,
        edgecolor: str | None = None,
        aes: dict[str, str] | None = None,
        label: str | None = None,
    ) -> Grammar:
        """Add a shaded ribbon band layer between ``ymin`` and ``ymax``.

        Parameters
        ----------
        alpha : float, optional
            Ribbon fill opacity in ``[0, 1]``.
        color : str, optional
            Fixed CSS/hex ribbon fill color.
        edgecolor : str, optional
            Boundary stroke color for the ribbon edges.
        aes : dict of str to str, optional
            Per-layer aesthetic mapping overrides (e.g. ``{"ymin": "lo", "ymax": "hi"}``).
        label : str, optional
            Legend label for an ungrouped layer.

        Returns
        -------
        Grammar
            New immutable ``Grammar`` with the ribbon layer appended.
        """
        return self._add_layer(
            {
                "geom": "ribbon",
                "alpha": alpha,
                "color": color,
                "edgecolor": edgecolor,
            },
            aes=aes,
            label=label,
        )

    def geom_hist(
        self,
        *,
        bins: int = 0,
        density: bool = False,
        cumulative: bool = False,
        alpha: float | None = None,
        color: str | None = None,
        edgecolor: str | None = None,
        aes: dict[str, str] | None = None,
        label: str | None = None,
    ) -> Grammar:
        """Add a histogram layer (``bins=0`` selects Freedman-Diaconis/Sturges auto bins).

        Parameters
        ----------
        bins : int, default 0
            Number of histogram bins (``0`` chooses automatic bin count in Rust).
        density : bool, default False
            Normalize histogram area to integrate to ``1.0``.
        cumulative : bool, default False
            Plot cumulative bin counts or cumulative probability density.
        alpha : float, optional
            Bar fill opacity in ``[0, 1]``.
        color : str, optional
            Fixed CSS/hex histogram fill color.
        edgecolor : str, optional
            Bar outline color.
        aes : dict of str to str, optional
            Per-layer aesthetic mapping overrides.
        label : str, optional
            Legend label for an ungrouped layer.

        Returns
        -------
        Grammar
            New immutable ``Grammar`` with the histogram layer appended.
        """
        return self._add_layer(
            {
                "geom": "hist",
                "bins": int(bins),
                "density": bool(density),
                "cumulative": bool(cumulative),
                "alpha": alpha,
                "color": color,
                "edgecolor": edgecolor,
            },
            aes=aes,
            label=label,
        )

    def geom_box(
        self,
        *,
        width: float | None = None,
        show_fliers: bool = True,
        show_means: bool = False,
        alpha: float | None = None,
        color: str | None = None,
        aes: dict[str, str] | None = None,
        label: str | None = None,
    ) -> Grammar:
        """Add a boxplot layer (supports grouped hue dodging automatically).

        Parameters
        ----------
        width : float, optional
            Box width in category units.
        show_fliers : bool, default True
            Display outlier markers beyond the whiskers.
        show_means : bool, default False
            Overlay group mean markers inside each box.
        alpha : float, optional
            Box fill opacity in ``[0, 1]``.
        color : str, optional
            Fixed CSS/hex box fill color.
        aes : dict of str to str, optional
            Per-layer aesthetic mapping overrides.
        label : str, optional
            Legend label for an ungrouped layer.

        Returns
        -------
        Grammar
            New immutable ``Grammar`` with the boxplot layer appended.
        """
        return self._add_layer(
            {
                "geom": "box",
                "width": width,
                "show_fliers": bool(show_fliers),
                "show_means": bool(show_means),
                "alpha": alpha,
                "color": color,
            },
            aes=aes,
            label=label,
        )

    def geom_violin(
        self,
        *,
        width: float | None = None,
        show_box: bool = True,
        show_median: bool = True,
        alpha: float | None = None,
        color: str | None = None,
        aes: dict[str, str] | None = None,
        label: str | None = None,
    ) -> Grammar:
        """Add a violin density distribution layer.

        Parameters
        ----------
        width : float, optional
            Violin width in category units.
        show_box : bool, default True
            Draw an inner interquartile-range box inside each violin.
        show_median : bool, default True
            Highlight the median line/marker inside each violin.
        alpha : float, optional
            Violin fill opacity in ``[0, 1]``.
        color : str, optional
            Fixed CSS/hex violin fill color.
        aes : dict of str to str, optional
            Per-layer aesthetic mapping overrides.
        label : str, optional
            Legend label for an ungrouped layer.

        Returns
        -------
        Grammar
            New immutable ``Grammar`` with the violin layer appended.
        """
        return self._add_layer(
            {
                "geom": "violin",
                "width": width,
                "show_box": bool(show_box),
                "show_median": bool(show_median),
                "alpha": alpha,
                "color": color,
            },
            aes=aes,
            label=label,
        )

    def geom_smooth(
        self,
        *,
        method: str = "ols",
        span: float = 0.75,
        window: int = 5,
        se: bool = True,
        linewidth: float | None = None,
        alpha: float | None = None,
        color: str | None = None,
        aes: dict[str, str] | None = None,
        label: str | None = None,
    ) -> Grammar:
        """Add a statistical trend smoother layer (``'ols'``, ``'loess'``, or ``'rolling'``).

        Parameters
        ----------
        method : {'ols', 'lm', 'linear', 'loess', 'rolling'}, default 'ols'
            Smoothing estimator compiled natively in Rust.
        span : float, default 0.75
            Neighborhood fraction in ``(0, 1]`` for LOESS smoothing.
        window : int, default 5
            Moving-average window length for ``method='rolling'``.
        se : bool, default True
            Shade a 95% confidence band around the fitted curve.
        linewidth : float, optional
            Fitted curve stroke width in points.
        alpha : float, optional
            Confidence-band opacity in ``[0, 1]``.
        color : str, optional
            Fixed CSS/hex curve color.
        aes : dict of str to str, optional
            Per-layer aesthetic mapping overrides.
        label : str, optional
            Legend label for an ungrouped layer.

        Returns
        -------
        Grammar
            New immutable ``Grammar`` with the smoother layer appended.
        """
        m = str(method).strip().lower()
        if m == "loess":
            method_spec: dict[str, Any] = {"kind": "loess", "span": float(span)}
        elif m == "rolling":
            method_spec = {"kind": "rolling", "window": int(window)}
        elif m in ("ols", "lm", "linear"):
            method_spec = {"kind": "ols"}
        else:
            raise ValueError(
                f"Unknown smooth method {method!r}; expected 'ols', 'loess', or 'rolling'"
            )
        return self._add_layer(
            {
                "geom": "smooth",
                "method": method_spec,
                "se": bool(se),
                "linewidth": linewidth,
                "alpha": alpha,
                "color": color,
            },
            aes=aes,
            label=label,
        )

    def geom_hline(
        self,
        yintercept: float,
        *,
        color: str | None = None,
        linewidth: float | None = None,
        linestyle: str | None = None,
        alpha: float | None = None,
        label: str | None = None,
    ) -> Grammar:
        """Add a horizontal reference line at ``yintercept``.

        Parameters
        ----------
        yintercept : float
            Vertical data-coordinate position of the horizontal line.
        color : str, optional
            CSS/hex line color.
        linewidth : float, optional
            Line stroke width in points.
        linestyle : str, optional
            Line dash style (``"-"``, ``"--"``, ``":"``, ``"-."``).
        alpha : float, optional
            Line opacity in ``[0, 1]``.
        label : str, optional
            Optional legend label for the reference line.

        Returns
        -------
        Grammar
            New immutable ``Grammar`` with the horizontal line layer appended.
        """
        return self._add_layer(
            {
                "geom": "h_line",
                "yintercept": float(yintercept),
                "color": color,
                "linewidth": linewidth,
                "linestyle": linestyle,
                "alpha": alpha,
            },
            label=label,
        )

    def geom_vline(
        self,
        xintercept: float,
        *,
        color: str | None = None,
        linewidth: float | None = None,
        linestyle: str | None = None,
        alpha: float | None = None,
        label: str | None = None,
    ) -> Grammar:
        """Add a vertical reference line at ``xintercept``.

        Parameters
        ----------
        xintercept : float
            Horizontal data-coordinate position of the vertical line.
        color : str, optional
            CSS/hex line color.
        linewidth : float, optional
            Line stroke width in points.
        linestyle : str, optional
            Line dash style (``"-"``, ``"--"``, ``":"``, ``"-."``).
        alpha : float, optional
            Line opacity in ``[0, 1]``.
        label : str, optional
            Optional legend label for the reference line.

        Returns
        -------
        Grammar
            New immutable ``Grammar`` with the vertical line layer appended.
        """
        return self._add_layer(
            {
                "geom": "v_line",
                "xintercept": float(xintercept),
                "color": color,
                "linewidth": linewidth,
                "linestyle": linestyle,
                "alpha": alpha,
            },
            label=label,
        )

    def facet_grid(
        self,
        rows: str | None = None,
        cols: str | None = None,
        *,
        share_x: bool = True,
        share_y: bool = True,
        row_order: Sequence[Any] | None = None,
        col_order: Sequence[Any] | None = None,
        margin_titles: bool | None = None,
    ) -> Grammar:
        """Facet into a 2D matrix of panels conditioned on ``rows`` and/or ``cols``.

        Parameters
        ----------
        rows : str, optional
            Column name partitioning panels across grid rows.
        cols : str, optional
            Column name partitioning panels across grid columns.
        share_x : bool, default True
            Share horizontal axis limits across columns.
        share_y : bool, default True
            Share vertical axis limits across rows.
        row_order : sequence of Any, optional
            Explicit ordered sequence of row facet levels.
        col_order : sequence of Any, optional
            Explicit ordered sequence of column facet levels.
        margin_titles : bool, optional
            Place facet labels on outer top/right margins (defaults to ``True`` when both
            ``rows`` and ``cols`` are specified).

        Returns
        -------
        Grammar
            New immutable ``Grammar`` with 2D grid faceting configured.
        """
        out = self._clone()
        mt = (
            (rows is not None and cols is not None)
            if margin_titles is None
            else bool(margin_titles)
        )
        facet: dict[str, Any] = {
            "kind": "grid",
            "share_x": bool(share_x),
            "share_y": bool(share_y),
            "margin_titles": mt,
        }
        if rows is not None:
            facet["rows"] = str(rows)
        if cols is not None:
            facet["cols"] = str(cols)
        if row_order is not None:
            facet["row_order"] = [str(v) for v in row_order]
        if col_order is not None:
            facet["col_order"] = [str(v) for v in col_order]
        out._spec["facet"] = facet
        return out

    def facet_wrap(
        self,
        by: str,
        *,
        ncol: int | None = None,
        scales: str = "fixed",
        order: Sequence[Any] | None = None,
    ) -> Grammar:
        """Facet into a 1D ribbon wrapped across ``ncol`` columns.

        Parameters
        ----------
        by : str
            Column name defining the facet panels.
        ncol : int, optional
            Maximum number of panel columns per row.
        scales : {'fixed', 'free', 'free_x', 'free_y'}, default 'fixed'
            Axis limit sharing mode across wrapped panels.
        order : sequence of Any, optional
            Explicit ordered sequence of facet levels.

        Returns
        -------
        Grammar
            New immutable ``Grammar`` with wrapped faceting configured.
        """
        out = self._clone()
        facet: dict[str, Any] = {
            "kind": "wrap",
            "by": str(by),
            "scales": str(scales).strip().lower(),
        }
        if ncol is not None:
            facet["ncol"] = int(ncol)
        if order is not None:
            facet["order"] = [str(v) for v in order]
        out._spec["facet"] = facet
        return out

    def scale_x(
        self,
        kind: str = "linear",
        *,
        base: float = 10.0,
        linthresh: float = 1.0,
        linscale: float = 1.0,
        linear_width: float = 1.0,
        limits: tuple[float, float] | None = None,
    ) -> Grammar:
        """Configure the x-axis scale transform and optional limits.

        Parameters
        ----------
        kind : {'linear', 'log', 'symlog', 'sqrt', 'asinh'}, default 'linear'
            Axis scale transformation kind.
        base : float, default 10.0
            Logarithm base for ``"log"`` and ``"symlog"`` scales.
        linthresh : float, default 1.0
            Linear region half-width around zero for ``"symlog"``.
        linscale : float, default 1.0
            Relative visual compression of the linear zone for ``"symlog"``.
        linear_width : float, default 1.0
            Scale parameter for ``"asinh"``.
        limits : tuple of (float, float), optional
            Optional explicit ``(xmin, xmax)`` x-axis bounds.

        Returns
        -------
        Grammar
            New immutable ``Grammar`` with updated x-scale specification.
        """
        out = self._clone()
        out._spec["scales"]["x"] = _build_axis_scale(
            kind,
            base=base,
            linthresh=linthresh,
            linscale=linscale,
            linear_width=linear_width,
        )
        if limits is not None:
            out._spec["scales"]["xlim"] = [float(limits[0]), float(limits[1])]
        return out

    def scale_y(
        self,
        kind: str = "linear",
        *,
        base: float = 10.0,
        linthresh: float = 1.0,
        linscale: float = 1.0,
        linear_width: float = 1.0,
        limits: tuple[float, float] | None = None,
    ) -> Grammar:
        """Configure the y-axis scale transform and optional limits.

        Parameters
        ----------
        kind : {'linear', 'log', 'symlog', 'sqrt', 'asinh'}, default 'linear'
            Axis scale transformation kind.
        base : float, default 10.0
            Logarithm base for ``"log"`` and ``"symlog"`` scales.
        linthresh : float, default 1.0
            Linear region half-width around zero for ``"symlog"``.
        linscale : float, default 1.0
            Relative visual compression of the linear zone for ``"symlog"``.
        linear_width : float, default 1.0
            Scale parameter for ``"asinh"``.
        limits : tuple of (float, float), optional
            Optional explicit ``(ymin, ymax)`` y-axis bounds.

        Returns
        -------
        Grammar
            New immutable ``Grammar`` with updated y-scale specification.
        """
        out = self._clone()
        out._spec["scales"]["y"] = _build_axis_scale(
            kind,
            base=base,
            linthresh=linthresh,
            linscale=linscale,
            linear_width=linear_width,
        )
        if limits is not None:
            out._spec["scales"]["ylim"] = [float(limits[0]), float(limits[1])]
        return out

    def scale_color(
        self,
        *,
        palette: str | None = None,
        colors: Sequence[str] | None = None,
        order: Sequence[Any] | None = None,
        limits: tuple[float, float] | None = None,
        discrete: bool | None = None,
    ) -> Grammar:
        """Configure categorical or continuous color scaling.

        Parameters
        ----------
        palette : str, optional
            Named Plotato colormap or palette cycle (e.g. ``"Viridis"``, ``"okabe_ito"``).
        colors : sequence of str, optional
            Explicit ordered sequence of CSS/hex colors for categorical levels.
        order : sequence of Any, optional
            Explicit ordering for categorical color levels.
        limits : tuple of (float, float), optional
            Explicit ``(vmin, vmax)`` bounds for continuous color scales.
        discrete : bool, optional
            Force discrete (``True``) or continuous (``False``) color mapping.

        Returns
        -------
        Grammar
            New immutable ``Grammar`` with updated color scale specification.
        """
        out = self._clone()
        cs: dict[str, Any] = {}
        if palette is not None:
            cs["palette"] = str(palette)
        if colors is not None:
            cs["colors"] = [str(c) for c in colors]
        if order is not None:
            cs["order"] = [str(v) for v in order]
        if limits is not None:
            cs["limits"] = [float(limits[0]), float(limits[1])]
        if discrete is not None:
            cs["discrete"] = bool(discrete)
        out._spec["scales"]["color"] = cs
        return out

    def scale_size(self, min_area: float, max_area: float) -> Grammar:
        """Set output marker area range ``(min_area, max_area)`` in square points.

        Parameters
        ----------
        min_area : float
            Minimum mapped marker area in square points.
        max_area : float
            Maximum mapped marker area in square points.

        Returns
        -------
        Grammar
            New immutable ``Grammar`` with updated size scale bounds.
        """
        out = self._clone()
        out._spec["scales"]["size_range"] = [float(min_area), float(max_area)]
        return out

    def lims(
        self,
        *,
        x: Sequence[float] | None = None,
        y: Sequence[float] | None = None,
    ) -> Grammar:
        """Set explicit x-axis and/or y-axis limits ``(min, max)``.

        Parameters
        ----------
        x : sequence of 2 float, optional
            Explicit ``(xmin, xmax)`` horizontal axis limits.
        y : sequence of 2 float, optional
            Explicit ``(ymin, ymax)`` vertical axis limits.

        Returns
        -------
        Grammar
            New immutable ``Grammar`` with updated axis limits.
        """
        out = self._clone()
        if x is not None:
            xv = [float(v) for v in x]
            if len(xv) != 2:
                raise ValueError(f"x limits must have 2 values, got {x!r}")
            out._spec["scales"]["xlim"] = xv
        if y is not None:
            yv = [float(v) for v in y]
            if len(yv) != 2:
                raise ValueError(f"y limits must have 2 values, got {y!r}")
            out._spec["scales"]["ylim"] = yv
        return out

    def labs(
        self,
        *,
        title: str | None = None,
        xlabel: str | None = None,
        ylabel: str | None = None,
        color: str | None = None,
        shape: str | None = None,
    ) -> Grammar:
        """Set figure title, axis labels, and legend/colorbar titles.

        Parameters
        ----------
        title : str, optional
            Figure super-title string.
        xlabel : str, optional
            Horizontal x-axis label string.
        ylabel : str, optional
            Vertical y-axis label string.
        color : str, optional
            Title for the color legend or colorbar.
        shape : str, optional
            Title for the marker-shape legend.

        Returns
        -------
        Grammar
            New immutable ``Grammar`` with updated labels.
        """
        out = self._clone()
        lbl = out._spec["labels"]
        if title is not None:
            lbl["title"] = str(title)
        if xlabel is not None:
            lbl["xlabel"] = str(xlabel)
        if ylabel is not None:
            lbl["ylabel"] = str(ylabel)
        if color is not None:
            lbl["color"] = str(color)
        if shape is not None:
            lbl["shape"] = str(shape)
        return out

    def title(self, text: str) -> Grammar:
        """Set the figure super-title.

        Parameters
        ----------
        text : str
            Super-title text string.

        Returns
        -------
        Grammar
            New immutable ``Grammar`` with ``title`` updated.
        """
        return self.labs(title=text)

    def xlabel(self, text: str) -> Grammar:
        """Set the horizontal x-axis label.

        Parameters
        ----------
        text : str
            Horizontal axis label string.

        Returns
        -------
        Grammar
            New immutable ``Grammar`` with ``xlabel`` updated.
        """
        return self.labs(xlabel=text)

    def ylabel(self, text: str) -> Grammar:
        """Set the vertical y-axis label.

        Parameters
        ----------
        text : str
            Vertical axis label string.

        Returns
        -------
        Grammar
            New immutable ``Grammar`` with ``ylabel`` updated.
        """
        return self.labs(ylabel=text)

    def theme(
        self,
        name: str | None = None,
        *,
        grid: bool | None = None,
        figsize: tuple[float, float] | None = None,
        refwidth: float | None = None,
        aspect: float | None = None,
        dpi: float | None = None,
        legend_loc: str | None = None,
        show_legend: bool | None = None,
        abc: str | None = None,
    ) -> Grammar:
        """Configure Plotato theme, layout sizing, legend placement, and panel lettering.

        Parameters
        ----------
        name : {'ultraplot', 'publication', 'nature', 'dark'}, optional
            Built-in Plotato theme preset name.
        grid : bool, optional
            Enable or disable background gridlines across panels.
        figsize : tuple of (float, float), optional
            Explicit overall figure ``(width, height)`` in inches.
        refwidth : float, optional
            Target reference subplot width in inches.
        aspect : float, optional
            Reference subplot width-to-height aspect ratio.
        dpi : float, optional
            Output raster resolution in dots per inch.
        legend_loc : str, optional
            Outer legend placement (``"right"``, ``"bottom"``, ``"top"``, ``"left"``).
        show_legend : bool, optional
            Explicitly show or hide unified legends and colorbars.
        abc : str, optional
            Automatic panel lettering template (e.g. ``"(a)"``, ``"a."``).

        Returns
        -------
        Grammar
            New immutable ``Grammar`` with updated theme settings.
        """
        out = self._clone()
        th = out._spec["theme"]
        if name is not None:
            th["name"] = str(name)
        if grid is not None:
            th["grid"] = bool(grid)
        if figsize is not None:
            th["size_in"] = [float(figsize[0]), float(figsize[1])]
        if refwidth is not None:
            th["ref_width_in"] = float(refwidth)
        if aspect is not None:
            th["ref_aspect"] = float(aspect)
        if dpi is not None:
            th["dpi"] = float(dpi)
        if legend_loc is not None:
            th["legend_loc"] = str(legend_loc)
        if show_legend is not None:
            th["show_legend"] = bool(show_legend)
        if abc is not None:
            th["abc"] = str(abc)
        return out

    def to_spec_dict(self) -> dict[str, Any]:
        """Return a deep copy of the declarative JSON-compatible grammar specification.

        Returns
        -------
        dict of str to Any
            Deep copy of the internal grammar spec dictionary.
        """
        return copy.deepcopy(self._spec)

    def to_spec_json(self) -> str:
        """Serialize the declarative grammar specification to JSON.

        Returns
        -------
        str
            JSON string representing this grammar specification.
        """
        return json.dumps(self._spec)

    def render(self) -> Figure:
        """Compile this grammar in Rust and return a Plotato :class:`Figure`.

        Returns
        -------
        Figure
            Rendered live Plotato figure ready for inspection or export.
        """
        if self._density_layers:
            from .grammar_plus import (
                _compile_density_only_grammar,
                _overlay_density_layers,
            )

            has_data_layers = any(
                layer.get("geom") not in ("h_line", "v_line")
                for layer in self._spec["layers"]
            )
            if not has_data_layers:
                compiled_spec, kde_table = _compile_density_only_grammar(self)
                prepared = _prepare_native_data(kde_table)
                handle = _native.compile_grammar_py(json.dumps(compiled_spec), prepared)
                return _figure_from_handle(handle)

            prepared = _prepare_native_data(self._data)
            handle = _native.compile_grammar_py(self.to_spec_json(), prepared)
            fig = _figure_from_handle(handle)
            _overlay_density_layers(self, fig)
            return fig

        prepared = _prepare_native_data(self._data)
        handle = _native.compile_grammar_py(self.to_spec_json(), prepared)
        return _figure_from_handle(handle)

    def build(self) -> Figure:
        """Compile this grammar to a :class:`Figure` (alias for :meth:`render`).

        Returns
        -------
        Figure
            Rendered live Plotato figure.
        """
        return self.render()

    def to_svg(self) -> str:
        """Compile and render directly to vector SVG text.

        Returns
        -------
        str
            UTF-8 SVG markup string.
        """
        return self.render().to_svg()

    def to_pdf(self) -> bytes:
        """Compile and render directly to vector PDF bytes.

        Returns
        -------
        bytes
            Raw PDF document bytes.
        """
        return self.render().to_pdf()

    def to_png(self, dpi: float | None = None) -> bytes:
        """Compile and render directly to PNG bytes.

        Parameters
        ----------
        dpi : float, optional
            Output raster resolution in dots per inch (defaults to figure DPI).

        Returns
        -------
        bytes
            PNG-encoded image bytes.
        """
        fig = self.render()
        return fig.to_png(dpi=dpi)

    def to_tiff(
        self,
        dpi: float | None = None,
        *,
        compression: str = "lzw",
        backend: str | None = None,
        alpha: bool | None = None,
    ) -> bytes:
        """Compile and render directly to publication lossless TIFF bytes.

        Parameters
        ----------
        dpi : float, optional
            Output raster resolution in dots per inch.
        compression : {'lzw', 'deflate', 'none'}, default 'lzw'
            Lossless TIFF compression codec.
        backend : str, optional
            Optional raster backend override (``"cpu"``, ``"wgpu"``).
        alpha : bool, optional
            Explicitly include or strip the alpha channel.

        Returns
        -------
        bytes
            Lossless TIFF-encoded image bytes.
        """
        fig = self.render()
        return fig.to_tiff(
            dpi=dpi, compression=compression, backend=backend, alpha=alpha
        )

    def to_html(self) -> str:
        """Compile and render directly to interactive HTML.

        Returns
        -------
        str
            Standalone interactive HTML5 document string.
        """
        return self.render().to_html()

    def save(self, path: str | Path, **kwargs: Any) -> Any:
        """Compile and save directly to ``.svg``, ``.pdf``, ``.png``, ``.tif``, ``.tiff``, ``.html``, or ``.typ``.

        Parameters
        ----------
        path : str or Path
            Output file path or writable file-like buffer forwarded to :meth:`Figure.save`.
        **kwargs : Any
            Additional export options (``dpi``, ``backend``, ``format``, ``transparent``)
            forwarded to :meth:`Figure.save`.

        Returns
        -------
        Path or None
            Output ``Path`` when writing to disk, or ``None`` for buffers.
        """
        return self.render().save(path, **kwargs)

    def _repr_svg_(self) -> str:
        return self.to_svg()

    def _repr_png_(self) -> bytes:
        return self.to_png()


def _build_axis_scale(
    kind: str,
    *,
    base: float,
    linthresh: float,
    linscale: float,
    linear_width: float,
) -> dict[str, Any]:
    k = str(kind).strip().lower()
    if k == "linear":
        return {"kind": "linear"}
    if k == "log":
        return {"kind": "log", "base": float(base)}
    if k == "symlog":
        return {
            "kind": "symlog",
            "linthresh": float(linthresh),
            "linscale": float(linscale),
            "base": float(base),
        }
    if k == "sqrt":
        return {"kind": "sqrt"}
    if k == "asinh":
        return {"kind": "asinh", "linear_width": float(linear_width)}
    raise ValueError(
        f"Unknown axis scale {kind!r}; expected 'linear', 'log', 'symlog', 'sqrt', or 'asinh'"
    )


def grammar(
    data: Any,
    x: str | None = None,
    y: str | None = None,
    *,
    color: str | None = None,
    hue: str | None = None,
    size: str | None = None,
    shape: str | None = None,
    group: str | None = None,
    ymin: str | None = None,
    ymax: str | None = None,
    label: str | None = None,
) -> Grammar:
    """Create a Rust-native Arrow declarative :class:`Grammar` builder over tabular data.

    Accepts pandas DataFrames, Polars DataFrames, PyArrow Tables, DuckDB relations,
    Narwhals frames, xarray Datasets, and dicts of arrays seamlessly.

    Parameters
    ----------
    data : Mapping, pandas.DataFrame, polars.DataFrame, pyarrow.Table, duckdb relation, or xarray.Dataset
        Columnar tabular data source converted zero-copy to Arrow for Rust compilation.
    x : str, optional
        Column name mapped to horizontal position.
    y : str, optional
        Column name mapped to vertical position.
    color : str, optional
        Column name mapped to stroke/fill color (categorical palette or continuous colormap).
    hue : str, optional
        Seaborn-style alias for ``color``.
    size : str, optional
        Column name mapped to marker area.
    shape : str, optional
        Column name mapped to marker symbol.
    group : str, optional
        Column name grouping observations into distinct paths.
    ymin : str, optional
        Column name for lower ribbon bounds.
    ymax : str, optional
        Column name for upper ribbon bounds.
    label : str, optional
        Column name mapped to point text labels.

    Returns
    -------
    Grammar
        Fluent immutable declarative plot specification builder.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> rng = np.random.default_rng(12)
    >>> x = np.linspace(0.0, 8.0, 50)
    >>> df = {"t": x, "response": np.exp(-0.3 * x) + 0.05 * rng.normal(size=50)}
    >>> fig = plt.grammar(df, x="t", y="response").geom_point().geom_smooth(method="loess").labs(xlabel="Time ($t$, s)", ylabel="Response ($R$)").render()
    >>> assert len(fig.to_svg()) > 0
    """
    return Grammar(
        data,
        x=x,
        y=y,
        color=color,
        hue=hue,
        size=size,
        shape=shape,
        group=group,
        ymin=ymin,
        ymax=ymax,
        label=label,
    )
