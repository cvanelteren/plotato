"""Point, line, bar, col, area, and ribbon geometry layers for Grammar+."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ._grammar import Grammar
from ._grammar_plus_core import (
    Aes,
    GrammarComponent,
    _coerce_mapping,
    _column_to_float_array,
    _extract_columns_dict,
    _resolve_fixed_color,
)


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
    mapping: Aes | Mapping[str, object] | None = None,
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
    mapping: Aes | Mapping[str, object] | None = None,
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
    mapping: Aes | Mapping[str, object] | None = None,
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
    mapping: Aes | Mapping[str, object] | None = None,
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
    mapping: Aes | Mapping[str, object] | None = None,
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
    mapping: Aes | Mapping[str, object] | None = None,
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
