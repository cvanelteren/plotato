"""Raincloud, flow, KDE, radar, parallel coordinates, and beeswarm methods for Plotato Axes."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, TYPE_CHECKING, cast
from ._typing import ArrayLike, ColorLike, ColorSequence, DataContainer
import numpy as np
from . import plot_types as _plot_types
from ._axes_helpers import (
    Mappable,
)
from .colors import Cycle
from .data import (
    is_sequence_of_sequences,
)

if TYPE_CHECKING:
    from .axes import Axes


if TYPE_CHECKING:
    from ._typing_protocols import _AxesMixinHost as _MixinBase
else:
    _MixinBase = object


class _AxesStatsRaincloudMixin(_MixinBase):
    """Raincloud, flow, KDE, radar, parallel coordinates, and beeswarm methods for Plotato Axes."""

    @staticmethod
    def _normalize_distribution_groups(
        data: ArrayLike | DataContainer,
    ) -> tuple[list[np.ndarray], list[str] | None]:
        """Normalize dict, DataFrame, 2D array, or sequence-of-arrays into `(groups, labels)`."""
        if hasattr(data, "columns") and hasattr(data, "iloc"):
            df_any: Any = data
            cols = [str(c) for c in df_any.columns]
            groups = [
                np.asarray(df_any[c], dtype=np.float64).ravel() for c in df_any.columns
            ]
            return groups, cols
        if isinstance(data, Mapping):
            labels = [str(k) for k in data.keys()]
            groups = [np.asarray(v, dtype=np.float64).ravel() for v in data.values()]
            return groups, labels
        if isinstance(data, np.ndarray) and data.ndim == 2:
            return [
                np.asarray(data[:, i], dtype=np.float64).ravel()
                for i in range(data.shape[1])
            ], None
        if is_sequence_of_sequences(data):
            return [np.asarray(g, dtype=np.float64).ravel() for g in data], None
        return [np.asarray(data, dtype=np.float64).ravel()], None

    @staticmethod
    def _normalize_color_list(
        colors: ColorLike | ColorSequence | None,
    ) -> list[str] | None:
        if colors is None:
            return None
        if isinstance(colors, str):
            return [colors]
        if isinstance(colors, Cycle):
            return list(colors.colors)
        if isinstance(colors, Sequence):
            return [str(c) for c in colors]
        return [str(colors)]

    def raincloud(
        self,
        data: ArrayLike | DataContainer,
        labels: Sequence[str] | None = None,
        horizontal: bool | None = None,
        *,
        orientation: str | None = None,
        positions: Sequence[float] | None = None,
        colors: ColorLike | ColorSequence | None = None,
        width: float = 0.38,
        box_width: float = 0.10,
        cloud_offset: float = 0.07,
        rain_offset: float = 0.24,
        jitter: float = 0.10,
        cloud_alpha: float | None = None,
        rain_alpha: float = 0.72,
        box_alpha: float = 0.92,
        alpha: float | None = None,
        marker_size: float | None = None,
        point_size: float | None = None,
        show_cloud: bool = True,
        show_box: bool = True,
        show_rain: bool | None = None,
        show_points: bool | None = None,
        show_means: bool = False,
        kde_points: int | None = None,
        gridsize: int | None = None,
        seed: int = 0,
        edgecolor: str | None = None,
        edgewidth: float = 1.0,
    ) -> Axes:
        r"""Draw a raincloud plot combining half-KDE clouds, compact IQR boxes, and jittered rain.

        Displays distribution density, quartile summary, and raw individual
        observations simultaneously for each group in vertical or horizontal
        layout.

        Parameters
        ----------
        data : sequence of 1D arrays, 2D array, or mapping of str to array-like
            Sample distributions for each group (a dict's keys supply default
            category labels when ``labels`` is ``None``).
        labels : sequence of str or None, optional
            Tick labels along the category axis.
        horizontal : bool or None, optional
            If ``True``, orient rainclouds horizontally along x; defaults to
            vertical when both ``horizontal`` and ``orientation`` are omitted.
        orientation : {'v', 'h', 'vertical', 'horizontal'} or None, optional
            Explicit string orientation overriding ``horizontal`` when set.
        positions : sequence of float or None, optional
            Category-axis center coordinates for each group.
        colors : str, sequence of str, or Cycle, optional
            Per-group color palette for clouds, boxes, and rain points.
        width : float, default 0.38
            Peak height/width of each half-KDE cloud in category-axis units.
        box_width : float, default 0.10
            Thickness of the inner interquartile box in category-axis units.
        cloud_offset : float, default 0.07
            Gap offset placing the half-KDE cloud baseline next to the box.
        rain_offset : float, default 0.24
            Offset placing the jittered raw observation strip on the opposite
            side of the box.
        jitter : float, default 0.10
            Half-width of uniform random jitter applied to rain points.
        cloud_alpha : float or None, optional
            Fill opacity of the half-KDE cloud in ``[0, 1]`` (falls back to
            ``alpha`` or ``0.55``).
        rain_alpha : float, default 0.72
            Opacity of the jittered rain scatter points in ``[0, 1]``.
        box_alpha : float, default 0.92
            Fill opacity of the compact IQR boxes in ``[0, 1]``.
        alpha : float or None, optional
            Convenience opacity override for ``cloud_alpha`` when set.
        marker_size : float or None, optional
            Marker area in points squared for rain points (falls back to
            ``point_size`` or ``14.0``).
        point_size : float or None, optional
            Alias for ``marker_size`` in points squared.
        show_cloud : bool, default True
            Whether to draw the translucent half-KDE density cloud.
        show_box : bool, default True
            Whether to draw the compact IQR boxplot with whiskers and median.
        show_rain : bool or None, optional
            Whether to draw the jittered raw observation points (falls back to
            ``show_points`` or ``True``).
        show_points : bool or None, optional
            Alias for ``show_rain``.
        show_means : bool, default False
            Whether to overlay group mean markers on each box.
        kde_points : int or None, optional
            Number of evaluation grid points per Gaussian KDE cloud (falls back
            to ``gridsize`` or ``128``).
        gridsize : int or None, optional
            Alias for ``kde_points``.
        seed : int, default 0
            Random seed for reproducible rain-point jitter.
        edgecolor : str or None, optional
            Outline color for KDE clouds, box borders, and whiskers.
        edgewidth : float, default 1.0
            Outline stroke width in points.

        Returns
        -------
        Axes
            This axes for chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> rng = np.random.default_rng(7)
        >>> scores = {
        ...     "Placebo": rng.normal(54.0, 7.5, size=75),
        ...     "Low Dose": rng.normal(63.0, 8.0, size=75),
        ...     "High Dose": rng.normal(71.5, 6.8, size=75),
        ... }
        >>> fig, ax = plt.subplots(refwidth=4.4, refheight=2.8)
        >>> ax.raincloud(scores, show_means=True, seed=7)
        >>> ax.format(ylabel="Biomarker score ($S$)", title="Dose-Group Raincloud")
        >>> fig.save("ax_raincloud_biomarker.svg")
        """
        groups, auto_labels = self._normalize_distribution_groups(data)
        n_groups = len(groups)
        eff_labels = (
            [str(lbl) for lbl in labels]
            if labels is not None
            else (auto_labels if auto_labels is not None else None)
        )
        if eff_labels is not None and len(eff_labels) != n_groups:
            raise ValueError(
                f"labels length ({len(eff_labels)}) != number of groups ({n_groups})"
            )
        pos_arr: np.ndarray | None = None
        if positions is not None:
            pos_arr = np.asarray(positions, dtype=np.float64).ravel()
            if pos_arr.size != n_groups:
                raise ValueError(
                    f"positions length ({pos_arr.size}) != number of groups ({n_groups})"
                )

        if orientation is not None:
            eff_horizontal = str(orientation).strip().lower().startswith("h")
        elif horizontal is not None:
            eff_horizontal = bool(horizontal)
        else:
            eff_horizontal = True

        eff_cloud_alpha = (
            float(cloud_alpha)
            if cloud_alpha is not None
            else (float(alpha) if alpha is not None else 0.68)
        )
        eff_marker_size = (
            float(marker_size)
            if marker_size is not None
            else (float(point_size) if point_size is not None else 14.0)
        )
        eff_show_rain = (
            bool(show_rain)
            if show_rain is not None
            else (bool(show_points) if show_points is not None else True)
        )
        eff_kde_points = (
            int(kde_points)
            if kde_points is not None
            else (int(gridsize) if gridsize is not None else 128)
        )
        color_list = self._normalize_color_list(colors)

        self._handle.add_raincloud(
            self._id,
            groups,
            labels=eff_labels,
            horizontal=eff_horizontal,
            width=float(width),
            box_width=float(box_width),
            cloud_offset=float(cloud_offset),
            rain_offset=float(rain_offset),
            jitter=float(jitter),
            cloud_alpha=eff_cloud_alpha,
            rain_alpha=float(rain_alpha),
            box_alpha=float(box_alpha),
            marker_size=eff_marker_size,
            show_cloud=bool(show_cloud),
            show_box=bool(show_box),
            show_rain=eff_show_rain,
            show_means=bool(show_means),
            kde_points=eff_kde_points,
            seed=int(seed),
            positions=pos_arr,
            colors=color_list,
            edgecolor=str(edgecolor) if edgecolor is not None else None,
            edgewidth=float(edgewidth),
        )
        return cast("Axes", self)

    def sankey(self, flows: object = None, **kwargs: Any) -> object:
        r"""Draw a classic or layered multi-stage Sankey flow diagram on this axes.

        Delegates to :func:`plotato.extra_plots.sankey`, supporting both
        classic signed 1D single-junction flows and multi-stage DAG
        ``(source, target, value)`` flow networks.

        Parameters
        ----------
        flows : 1D array-like, sequence of tuples/dicts, or mapping, optional
            Signed 1D flow magnitudes (classic mode) or directed flow links
            ``(source, target, value)`` / dicts / ``{(source, target): value}``
            (layered multi-stage mode).
        **kwargs : Any
            Additional options forwarded to :func:`plotato.extra_plots.sankey`,
            including ``nodes``, ``links``, ``layers``, ``style``, ``colors``,
            ``align``, ``flow_alpha``, ``show_values``, and classic mode
            options.

        Returns
        -------
        SankeyDiagram or ClassicSankeyDiagram
            Structured diagram handle exposing rendered nodes, flows, labels,
            and layout coordinates.

        Examples
        --------
        >>> import plotato as plt
        >>> edges = [
        ...     ("Coal", "Power", 30.0), ("Gas", "Power", 45.0), ("Wind", "Power", 25.0),
        ...     ("Power", "Industry", 52.0), ("Power", "Homes", 36.0), ("Power", "Loss", 12.0),
        ... ]
        >>> fig, ax = plt.subplots(refwidth=4.8, refheight=2.8)
        >>> ax.sankey(edges, style="budget", show_values=True)
        >>> ax.format(title="Power Flow Diagram (GW)")
        >>> fig.save("ax_sankey_power.svg")
        """
        from . import extra_plots as _extra_plots

        if TYPE_CHECKING:
            self = cast("Axes", self)
        return _extra_plots.sankey(self, flows, **kwargs)

    def treemap(self, values: ArrayLike, **kwargs: Any) -> Axes:
        r"""Draw a flat or hierarchical squarified treemap partitioning area by ``values``.

        Delegates to :func:`plotato.extra_plots.treemap` using the
        Bruls-Huizing-van Wijk squarified layout with auto-fitted labels.

        Parameters
        ----------
        values : sequence of float, ndarray, or mapping (flat or nested)
            Positive tile weights as a 1D sequence, a flat ``dict[str, float]``,
            or a nested mapping for hierarchical treemaps.
        **kwargs : Any
            Additional options forwarded to :func:`plotato.extra_plots.treemap`,
            including ``labels``, ``colors``, ``cmap``, ``pad``, ``alpha``,
            ``show_values``, and ``fmt``.

        Returns
        -------
        Axes
            This axes for chaining.

        Examples
        --------
        >>> import plotato as plt
        >>> storage = {"Genomics": 420.0, "Imaging": 310.0, "Simulations": 260.0, "Logs": 95.0}
        >>> fig, ax = plt.subplots(refwidth=4.4, refheight=2.8)
        >>> ax.treemap(storage, show_values=True, fmt="{:.0f} TB", pad=0.02)
        >>> ax.format(title="Research Cluster Storage Allocation")
        >>> fig.save("ax_treemap_storage.svg")
        """
        from . import extra_plots as _extra_plots

        if TYPE_CHECKING:
            self = cast("Axes", self)
        return _extra_plots.treemap(self, values, **kwargs)

    def ribbon(self, matrix_or_dict: Any, **kwargs: Any) -> Axes:
        r"""Draw smooth cubic-Bezier ranked ribbons or bipartite/alluvial flow bands.

        Convenience method delegating to :func:`plotato.extra_plots.ribbon`.

        Parameters
        ----------
        matrix_or_dict : 2D array-like, mapping, sequence of records, or DataFrame
            Stage-share matrix ``(n_categories, n_steps)``, dict of stage
            sequences, bipartite transition matrix/flows, or long-form alluvial
            table.
        **kwargs : Any
            Additional options forwarded to :func:`plotato.extra_plots.ribbon`,
            including ``x``, ``labels``, ``colors``, ``alpha``, ``gap``,
            ``transition``, ``period_col``, and ``topic_col``.

        Returns
        -------
        Axes
            This axes for chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> shares = {"Python": [28, 36, 44, 51], "Rust": [6, 12, 20, 27], "C++": [42, 34, 24, 15], "Other": [24, 18, 12, 7]}
        >>> years = np.array([2020, 2022, 2024, 2026], dtype=float)
        >>> fig, ax = plt.subplots(refwidth=4.6, refheight=2.8)
        >>> ax.ribbon(shares, x=years, alpha=0.78)
        >>> ax.format(xlabel="Year ($t$)", title="Language Share Evolution")
        >>> fig.save("ax_ribbon_languages.svg")
        """
        from . import extra_plots as _extra_plots

        if TYPE_CHECKING:
            self = cast("Axes", self)
        return _extra_plots.ribbon(self, matrix_or_dict, **kwargs)

    def hist2d(
        self, x: ArrayLike, y: ArrayLike, bins: Any = 25, **kwargs: Any
    ) -> Mappable:
        r"""Draw a 2D bivariate histogram using ``numpy.histogram2d`` and ``pcolormesh``.

        Convenience method delegating to :func:`plotato.plot_types.hist2d`.

        Parameters
        ----------
        x : 1D array-like
            Sample x-coordinates (flattened internally; non-finite pairs are
            dropped).
        y : 1D array-like
            Sample y-coordinates matching the length of ``x``.
        bins : int, tuple of (int, int), or sequence of array-like, default 25
            Bin count(s) or explicit ``[xedges, yedges]`` arrays forwarded to
            ``numpy.histogram2d``.
        **kwargs : Any
            Additional options forwarded to :func:`plotato.plot_types.hist2d`,
            including ``range``, ``cmap``, ``density``, ``norm``, ``colorbar``,
            and ``colorbar_kw``.

        Returns
        -------
        Mappable
            Color-mapping handle for the rendered 2D histogram mesh.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> rng = np.random.default_rng(16)
        >>> x = rng.normal(0.0, 1.2, size=1800)
        >>> y = -0.55 * x + rng.normal(0.0, 0.85, size=1800)
        >>> fig, ax = plt.subplots(refwidth=3.8, refheight=3.2)
        >>> ax.hist2d(x, y, bins=(28, 28), cmap="inferno", colorbar="r")
        >>> ax.format(xlabel="Velocity ($v_x$, m/s)", ylabel="Velocity ($v_y$, m/s)")
        >>> fig.save("ax_hist2d_velocity.svg")
        """
        if TYPE_CHECKING:
            self = cast("Axes", self)
        return _plot_types.hist2d(self, x, y, bins=bins, **kwargs)

    def kde(self, data: ArrayLike | DataContainer, **kwargs: Any) -> Axes:
        r"""Draw a 1D Gaussian kernel density estimate curve with optional shading and rug.

        Convenience method delegating to :func:`plotato.plot_types.kde`.

        Parameters
        ----------
        data : array-like
            1D (or flattenable) numeric sample values; non-finite entries are
            ignored before KDE evaluation.
        **kwargs : Any
            Additional options forwarded to :func:`plotato.plot_types.kde`,
            including ``gridsize``, ``bandwidth``, ``color``, ``linewidth``,
            ``fill``, ``alpha``, ``label``, ``horizontal``, and ``rug``.

        Returns
        -------
        Axes
            This axes for chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> rng = np.random.default_rng(33)
        >>> lifetimes = rng.gamma(shape=4.2, scale=2.5, size=300)
        >>> fig, ax = plt.subplots(refwidth=4.2, refheight=2.6)
        >>> ax.kde(lifetimes, color="#1d4ed8", fill=True, rug=True, label="Decay")
        >>> ax.format(xlabel="Lifetime ($\\tau$, ns)", ylabel="Density ($p(\\tau)$)")
        >>> ax.legend(loc="ur")
        >>> fig.save("ax_kde_lifetime.svg")
        """
        if TYPE_CHECKING:
            self = cast("Axes", self)
        return _plot_types.kde(self, data, **kwargs)

    def radar(
        self, values: ArrayLike, labels: Sequence[str] | None = None, **kwargs: Any
    ) -> Axes:
        r"""Draw a multi-variable radar (spider) chart with closed polygonal or circular rings.

        Delegates to :func:`plotato.extra_plots.radar` for rendering one or
        more multivariate profiles across shared radial spokes.

        Parameters
        ----------
        values : 1D array-like, 2D array-like, or mapping of str to sequence of float
            Metric scores across at least 3 variables (1D vector, 2D array of
            shape ``(n_series, M)``, or dict ``{series_name: scores}``).
        labels : sequence of str or None, optional
            Axis spoke labels displayed around the perimeter.
        **kwargs : Any
            Additional options forwarded to :func:`plotato.extra_plots.radar`,
            including ``series_labels``, ``colors``, ``alpha``, ``fill``,
            ``vmax``, ``r_lim``, ``circular``, ``n_rings``, and ``legend``.

        Returns
        -------
        Axes
            This axes for chaining.

        Examples
        --------
        >>> import plotato as plt
        >>> dims = ["Speed", "Accuracy", "Memory", "Stability", "Portability"]
        >>> scores = {"Engine v1": [0.72, 0.85, 0.68, 0.80, 0.75], "Engine v2": [0.94, 0.91, 0.88, 0.90, 0.93]}
        >>> fig, ax = plt.subplots(refwidth=3.8, refheight=3.8)
        >>> ax.radar(scores, labels=dims, vmax=1.0, legend="ur")
        >>> ax.format(title="Renderer Release Comparison")
        >>> fig.save("ax_radar_renderer.svg")
        """
        from . import extra_plots as _extra_plots

        if TYPE_CHECKING:
            self = cast("Axes", self)
        return _extra_plots.radar(self, values, labels=labels, **kwargs)

    radar_chart = radar

    spider = radar

    def parallel_coords(
        self,
        data: ArrayLike | DataContainer,
        columns: Sequence[str] | None = None,
        **kwargs: Any,
    ) -> Axes:
        r"""Draw a parallel coordinates plot across multidimensional numeric features.

        Delegates to :func:`plotato.extra_plots.parallel_coords`, mapping each
        feature column onto an evenly spaced vertical axis with optional
        per-column normalization and group coloring.

        Parameters
        ----------
        data : 2D array-like, mapping of str to array-like, or DataFrame
            Multivariate observations of shape ``(n_samples, n_features)`` (at
            least 2 numeric columns), a dict of 1D arrays, or a DataFrame.
        columns : sequence of str or None, optional
            Ordered feature labels for each vertical parallel axis.
        **kwargs : Any
            Additional options forwarded to
            :func:`plotato.extra_plots.parallel_coords`, including ``groups``,
            ``hue``, ``class_column``, ``normalize``, ``curved``, ``colors``,
            ``alpha``, ``linewidth``, and ``legend``.

        Returns
        -------
        Axes
            This axes for chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> rng = np.random.default_rng(41)
        >>> mat = np.column_stack([
        ...     rng.normal(5.0, 1.0, 30), rng.normal(3.0, 0.6, 30),
        ...     rng.normal(2.2, 0.8, 30), rng.normal(0.9, 0.3, 30),
        ... ])
        >>> labels = np.repeat(["Class A", "Class B"], 15)
        >>> fig, ax = plt.subplots(refwidth=4.6, refheight=2.8)
        >>> ax.parallel_coords(mat, columns=["Sepal L", "Sepal W", "Petal L", "Petal W"], groups=labels, legend="ur")
        >>> ax.format(title="Multivariate Morphology")
        >>> fig.save("ax_parallel_coords.svg")
        """
        from . import extra_plots as _extra_plots

        if TYPE_CHECKING:
            self = cast("Axes", self)
        return _extra_plots.parallel_coords(self, data, columns=columns, **kwargs)

    parallel_coordinates = parallel_coords

    def beeswarm(self, *args: Any, **kwargs: Any) -> Axes:
        r"""Draw a non-overlapping categorical or SHAP-style feature-colored beeswarm plot.

        Delegates to :func:`plotato.extra_plots.beeswarm` using deterministic
        Clarke-Eklund swarm packing so individual observations never overlap.

        Parameters
        ----------
        *args : Any
            Positional arguments forwarded to
            :func:`plotato.extra_plots.beeswarm` (typically ``dataset`` as a
            sequence of 1D arrays, 2D array, mapping, or DataFrame, plus
            optional ``positions`` and ``labels``).
        **kwargs : Any
            Additional keyword arguments forwarded to
            :func:`plotato.extra_plots.beeswarm`, including ``labels``,
            ``colors``, ``s``, ``width``, ``alpha``, ``orientation``,
            ``feature_values``, ``cmap``, ``colorbar``, and ``zero_line``.

        Returns
        -------
        Axes or Mappable
            Returns ``self`` (or a :class:`~plotato.axes.Mappable` in
            feature-colormapped SHAP mode).

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> rng = np.random.default_rng(25)
        >>> g1 = rng.normal(10.0, 1.4, size=40)
        >>> g2 = rng.normal(13.2, 1.8, size=40)
        >>> g3 = rng.normal(15.6, 1.5, size=40)
        >>> fig, ax = plt.subplots(refwidth=4.4, refheight=2.8)
        >>> ax.beeswarm([g1, g2, g3], labels=["Ctrl", "Low", "High"], s=22.0)
        >>> ax.format(ylabel="Response ($R$, mV)", title="Treatment Beeswarm")
        >>> fig.save("ax_beeswarm_treatment.svg")
        """
        from . import extra_plots as _extra_plots

        if TYPE_CHECKING:
            self = cast("Axes", self)
        return _extra_plots.beeswarm(self, *args, **kwargs)
