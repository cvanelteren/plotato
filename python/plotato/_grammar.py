"""Rust-native Arrow declarative grammar of graphics (`Grammar` and `grammar`).

Compiles declarative specifications (aesthetics, geoms, facets, scales, and themes)
through Plotato's shared `plotato-grammar` Rust engine. Ingests PyArrow Tables,
Polars DataFrames, and DuckDB relations directly via the Apache Arrow C Stream
PyCapsule interface (`__arrow_c_stream__`), and also supports pandas DataFrames,
Narwhals containers, xarray Datasets, and dicts of arrays with zero extra dependencies.
"""

from __future__ import annotations

import copy
from typing import Any, cast
from ._typing import ArrayLike, DataContainer

from ._grammar_data import _build_axis_scale as _build_axis_scale
from ._grammar_data import _figure_from_handle as _figure_from_handle
from ._grammar_data import _has_arrow_c_stream as _has_arrow_c_stream
from ._grammar_data import _normalize_col_array as _normalize_col_array
from ._grammar_data import _prepare_native_data as _prepare_native_data
from ._grammar_data import _unwrap_data as _unwrap_data
from ._grammar_geoms import _GrammarGeomsMixin as _GrammarGeomsMixin
from ._grammar_render import _GrammarRenderMixin as _GrammarRenderMixin
from ._grammar_scales import _GrammarScalesMixin as _GrammarScalesMixin


class Grammar(_GrammarGeomsMixin, _GrammarScalesMixin, _GrammarRenderMixin):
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
        data: ArrayLike | DataContainer | None,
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
            return cast("Grammar", other._apply_to(self))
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


def grammar(
    data: ArrayLike | DataContainer,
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


__all__ = ["Grammar", "grammar"]
