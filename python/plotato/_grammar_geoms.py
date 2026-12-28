"""Geometry layer methods for Plotato Grammar."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ._grammar import Grammar


if TYPE_CHECKING:
    from ._typing_hosts import _GrammarMixinHost as _MixinBase
else:
    _MixinBase = object


class _GrammarGeomsMixin(_MixinBase):
    """Mixin providing methods for ``Grammar``."""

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
