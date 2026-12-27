"""Distribution, smoothing, and reference-line geometry layers for Grammar+."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from ._grammar_plus_core import Aes, _coerce_mapping, _resolve_fixed_color
from ._grammar_plus_geoms_a import GeomLayer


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
