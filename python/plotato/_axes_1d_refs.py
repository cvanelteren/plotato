"""Reference lines, parametric, step, lollipop, stairs, eventplot, and arrow methods for Plotato Axes."""

from __future__ import annotations

from typing import Any, TYPE_CHECKING, cast
from ._typing import (
    ArrayLike,
    ColorLike,
    ColorSequence,
    GuidePlacement,
    LabelLike,
    LineStyleLike,
    NumericScalar,
)
import numpy as np
from . import data as _mp_data
from . import plot_types as _plot_types
from ._axes_helpers import (
    Mappable,
    _ArtistHandle,
    _coerce_zorder,
)
from ._typing import StepWhere
from .colors import Colormap, rgba_to_hex

if TYPE_CHECKING:
    from .axes import Axes


if TYPE_CHECKING:
    from ._typing_protocols import _AxesMixinHost as _MixinBase
else:
    _MixinBase = object


class _Axes1DRefsMixin(_MixinBase):
    """Reference lines, parametric, step, lollipop, stairs, eventplot, and arrow methods for Plotato Axes."""

    def axhline(
        self,
        y: NumericScalar | ArrayLike = 0.0,
        xmin: float = 0.0,
        xmax: float = 1.0,
        *,
        color: str | None = None,
        c: str | None = None,
        linewidth: float | None = None,
        lw: float | None = None,
        linestyle: LineStyleLike | None = None,
        ls: LineStyleLike | None = None,
        alpha: float = 1.0,
        label: str | None = None,
        zorder: float | None = None,
        clip_on: bool | None = None,
        **extra_kwargs: object,
    ) -> Axes:
        r"""Add a horizontal reference line across the axes at ``y``.

        Draws a straight horizontal guide spanning normalized axes x-fraction
        ``[xmin, xmax]`` at data coordinate ``y``.

        Parameters
        ----------
        y : float or datetime-like, default 0.0
            Vertical data coordinate at which to place the horizontal line.
        xmin : float, default 0.0
            Left endpoint in normalized axes coordinates ``[0, 1]``.
        xmax : float, default 1.0
            Right endpoint in normalized axes coordinates ``[0, 1]``.
        color : str or None, optional
            Line stroke color string.
        c : str or None, optional
            Short alias for ``color``.
        linewidth : float or None, optional
            Line stroke width in points.
        lw : float or None, optional
            Short alias for ``linewidth`` in points.
        linestyle : str or None, optional
            Line dash pattern (e.g. ``'--'``, ``':'``, ``'-.'``).
        ls : str or None, optional
            Short alias for ``linestyle``.
        alpha : float, default 1.0
            Line opacity in ``[0, 1]``.
        label : str or None, optional
            Legend label for the reference line.
        zorder : float or None, optional
            Drawing order relative to other artists.
        clip_on : bool or None, optional
            Optional clipping flag for Matplotlib API compatibility.
        **extra_kwargs : Any
            Additional line styling keyword arguments.

        Returns
        -------
        Axes
            This axes for chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> x = np.linspace(0.0, 10.0, 100)
        >>> y = 1.0 - np.exp(-0.5 * x) * np.cos(2.0 * x)
        >>> fig, ax = plt.subplots(refwidth=4.4, refheight=2.6)
        >>> ax.plot(x, y, color="#1d4ed8", linewidth=1.8, label="Step response")
        >>> ax.axhline(1.0, color="#dc2626", linestyle="--", linewidth=1.2, label="Steady state")
        >>> ax.format(xlabel="Time ($t$, s)", ylabel="Output ($y$)")
        >>> ax.legend(loc="lr")
        >>> fig.save("axhline_step_response.svg")
        """
        if _mp_data.is_datetime_scalar(y):
            self._is_datetime_y = True
        eff_col = color if color is not None else c
        eff_lw = linewidth if linewidth is not None else lw
        eff_ls_raw = linestyle if linestyle is not None else ls
        if eff_ls_raw is None and "dashes" in extra_kwargs:
            eff_ls_raw = (0, extra_kwargs["dashes"])
        if eff_ls_raw is not None and not isinstance(eff_ls_raw, str):
            from ._patches_coerce import _normalize_linestyle

            eff_ls = _normalize_linestyle(eff_ls_raw)
        else:
            eff_ls = eff_ls_raw
        self._handle.add_hline(
            self._id,
            _mp_data.coerce_coord_scalar(y),
            xmin_frac=float(xmin),
            xmax_frac=float(xmax),
            color=eff_col,
            linewidth=eff_lw,
            linestyle=eff_ls,
            alpha=float(alpha),
            label=label,
            zorder=_coerce_zorder(zorder),
        )
        self.lines.append(
            _ArtistHandle(
                self,
                kind="line",
                label=label,
                color=eff_col,
                linewidth=eff_lw,
                linestyle=eff_ls,
                alpha=float(alpha),
            )
        )
        return cast("Axes", self)

    def axvline(
        self,
        x: NumericScalar | ArrayLike = 0.0,
        ymin: float = 0.0,
        ymax: float = 1.0,
        *,
        color: str | None = None,
        c: str | None = None,
        linewidth: float | None = None,
        lw: float | None = None,
        linestyle: LineStyleLike | None = None,
        ls: LineStyleLike | None = None,
        alpha: float = 1.0,
        label: str | None = None,
        zorder: float | None = None,
        clip_on: bool | None = None,
        **extra_kwargs: object,
    ) -> Axes:
        r"""Add a vertical reference line across the axes at ``x``.

        Draws a straight vertical guide spanning normalized axes y-fraction
        ``[ymin, ymax]`` at data coordinate ``x``.

        Parameters
        ----------
        x : float or datetime-like, default 0.0
            Horizontal data coordinate at which to place the vertical line.
        ymin : float, default 0.0
            Bottom endpoint in normalized axes coordinates ``[0, 1]``.
        ymax : float, default 1.0
            Top endpoint in normalized axes coordinates ``[0, 1]``.
        color : str or None, optional
            Line stroke color string.
        c : str or None, optional
            Short alias for ``color``.
        linewidth : float or None, optional
            Line stroke width in points.
        lw : float or None, optional
            Short alias for ``linewidth`` in points.
        linestyle : str or None, optional
            Line dash pattern (e.g. ``'--'``, ``':'``, ``'-.'``).
        ls : str or None, optional
            Short alias for ``linestyle``.
        alpha : float, default 1.0
            Line opacity in ``[0, 1]``.
        label : str or None, optional
            Legend label for the vertical reference line.
        zorder : float or None, optional
            Drawing order relative to other artists.
        clip_on : bool or None, optional
            Optional clipping flag for Matplotlib API compatibility.
        **extra_kwargs : Any
            Additional line styling keyword arguments.

        Returns
        -------
        Axes
            This axes for chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> wl = np.linspace(380.0, 740.0, 180)
        >>> spec = np.exp(-0.5 * ((wl - 532.0) / 18.0) ** 2)
        >>> fig, ax = plt.subplots(refwidth=4.4, refheight=2.6)
        >>> ax.plot(wl, spec, color="#0f766e", linewidth=1.8, label="Emission")
        >>> ax.axvline(532.0, color="#dc2626", linestyle="--", linewidth=1.2, label="532 nm peak")
        >>> ax.format(xlabel="Wavelength ($\\lambda$, nm)", ylabel="Intensity ($I$)")
        >>> ax.legend(loc="ur")
        >>> fig.save("axvline_emission_peak.svg")
        """
        if _mp_data.is_datetime_scalar(x):
            self._is_datetime_x = True
        eff_col = color if color is not None else c
        eff_lw = linewidth if linewidth is not None else lw
        eff_ls_raw = linestyle if linestyle is not None else ls
        if eff_ls_raw is None and "dashes" in extra_kwargs:
            eff_ls_raw = (0, extra_kwargs["dashes"])
        if eff_ls_raw is not None and not isinstance(eff_ls_raw, str):
            from ._patches_coerce import _normalize_linestyle

            eff_ls = _normalize_linestyle(eff_ls_raw)
        else:
            eff_ls = eff_ls_raw
        self._handle.add_vline(
            self._id,
            _mp_data.coerce_coord_scalar(x),
            ymin_frac=float(ymin),
            ymax_frac=float(ymax),
            color=eff_col,
            linewidth=eff_lw,
            linestyle=eff_ls,
            alpha=float(alpha),
            label=label,
            zorder=_coerce_zorder(zorder),
        )
        self.lines.append(
            _ArtistHandle(
                self,
                kind="line",
                label=label,
                color=eff_col,
                linewidth=eff_lw,
                linestyle=eff_ls,
                alpha=float(alpha),
            )
        )
        return cast("Axes", self)

    def parametric(
        self,
        x: ArrayLike,
        y: ArrayLike | None = None,
        c: ColorLike | ColorSequence | None = None,
        *,
        color: ColorLike | ColorSequence | None = None,
        values: ArrayLike | None = None,
        labels: LabelLike | None = None,
        legend: GuidePlacement | None = None,
        legend_kw: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> Mappable:
        r"""Plot a color-graded parametric polyline colored by ``c``, ``values``, or ``color``.

        Delegates to :func:`plotato.plot_types.parametric` and returns a
        :class:`~plotato.axes.Mappable` that supports continuous or discrete
        colorbars and optional legends.

        Parameters
        ----------
        x : 1D array-like
            X-coordinates of length ``N`` (or y-coordinates when ``y`` is
            ``None``).
        y : 1D array-like or None, optional
            Y-coordinates matching the length of ``x`` along the parametric curve.
        c : 1D array-like of float or str, optional
            Per-vertex (length ``N``) or per-segment (length ``N - 1``) scalar
            or categorical coloring variable (defaults to normalized arc length).
        color : 1D array-like or str or None, optional
            Alternative coloring array or explicit color override when ``c`` is
            omitted.
        values : 1D array-like or None, optional
            UltraPlot-style alias for ``c`` supplying scalar parameter values.
        labels : sequence of str or None, optional
            Categorical tick labels corresponding to discrete segments along
            the parametric trajectory.
        legend : bool, str, or None, optional
            If truthy (or location string like ``'ur'``), attach a legend.
        legend_kw : dict of str to Any or None, optional
            Keyword arguments forwarded to ``self.legend()``.
        **kwargs : Any
            Additional keyword arguments forwarded to
            :func:`plotato.plot_types.parametric`, such as ``cmap``, ``vmin``,
            ``vmax``, ``norm``, ``levels``, ``linewidth``, ``alpha``, and
            ``colorbar``.

        Returns
        -------
        Mappable
            Color-mapping handle for the parametric curve.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> t = np.linspace(0.0, 2.0 * np.pi, 200)
        >>> x = np.sin(2.0 * t)
        >>> y = np.sin(3.0 * t)
        >>> fig, ax = plt.subplots(refwidth=3.8, refheight=3.4)
        >>> m = ax.parametric(x, y, c=t, cmap="plasma", linewidth=2.4, colorbar="r",
        ...                   colorbar_kw={"label": "Phase ($\\theta$, rad)"})
        >>> ax.format(xlabel="Oscillator X ($x$)", ylabel="Oscillator Y ($y$)", aspect="equal")
        >>> fig.save("ax_parametric_lissajous.svg")
        """
        if labels is not None and "label" not in kwargs:
            kwargs["label"] = labels if isinstance(labels, str) else str(labels)
        eff_c = c if c is not None else values
        if color is not None:
            # Handle single color string, single RGB(A) tuple, or list of colors
            if isinstance(color, str):
                kwargs.setdefault("cmap", Colormap([color, color]))
            elif (
                isinstance(color, (tuple, list))
                and len(color) in (3, 4)
                and all(isinstance(v, (int, float, np.number)) for v in color)
            ):
                hx = rgba_to_hex(
                    tuple(float(np.asarray(v, dtype=np.float64)) for v in color),
                    include_alpha=(len(color) == 4),
                )
                kwargs.setdefault("cmap", Colormap([hx, hx]))
            elif isinstance(color, (list, tuple, np.ndarray)) and len(color) > 0:
                col_list: list[str] = []
                for item in color:
                    if isinstance(item, str):
                        col_list.append(item)
                    elif isinstance(item, (tuple, list, np.ndarray)) and len(item) in (
                        3,
                        4,
                    ):
                        col_list.append(
                            rgba_to_hex(
                                tuple(float(v) for v in item),
                                include_alpha=(len(item) == 4),
                            )
                        )
                if col_list:
                    kwargs.setdefault("cmap", Colormap(col_list))
                    if eff_c is None:
                        n_pts = len(np.asarray(x).ravel())
                        eff_c = np.linspace(0.0, 1.0, n_pts)
        if TYPE_CHECKING:
            self = cast("Axes", self)
        mappable = _plot_types.parametric(self, x, y, c=eff_c, **kwargs)
        if legend is not None and legend is not False:
            self._maybe_add_guides(mappable, legend=legend, legend_kw=legend_kw)
        return mappable

    def step(
        self,
        x: ArrayLike,
        y: ArrayLike | None = None,
        where: StepWhere = "pre",
        **kwargs: object,
    ) -> Axes:
        r"""Plot a piecewise-constant vertical step curve.

        Convenience method delegating to :func:`plotato.extra_plots.step`.

        Parameters
        ----------
        x : 1D array-like
            Monotonic x-coordinates (or y-values when ``y`` is omitted).
        y : 1D array-like or None, optional
            Step heights at each x-coordinate matching the length of ``x``.
        where : {'pre', 'mid', 'post'}, default 'pre'
            Placement of vertical step transitions relative to ``x``.
        **kwargs : Any
            Line styling forwarded to :meth:`plot` (such as ``color``,
            ``linewidth``, ``linestyle``, ``alpha``, ``label``).

        Returns
        -------
        Axes
            This axes for chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> t = np.arange(0, 10, dtype=float)
        >>> state = np.array([0.0, 1.0, 1.0, 2.0, 2.0, 1.5, 3.0, 3.0, 2.5, 2.5])
        >>> fig, ax = plt.subplots(refwidth=4.4, refheight=2.6)
        >>> ax.step(t, state, where="post", color="#0f766e", linewidth=2.0, label="Queue depth")
        >>> ax.format(xlabel="Step ($k$)", ylabel="Active jobs ($N$)")
        >>> ax.legend(loc="ul")
        >>> fig.save("ax_step_queue.svg")
        """
        from . import extra_plots as _extra_plots

        if TYPE_CHECKING:
            self = cast("Axes", self)
        return _extra_plots.step(self, x, y=y, where=where, **kwargs)

    def stepx(
        self,
        y: ArrayLike,
        x: ArrayLike | None = None,
        where: str = "pre",
        **kwargs: object,
    ) -> Axes:
        r"""Plot an axis-swapped piecewise-constant step curve along ``y``.

        Convenience method delegating to :func:`plotato.extra_plots.stepx`.

        Parameters
        ----------
        y : 1D array-like
            Vertical coordinate values along the y-axis (or x-values when ``x``
            is omitted).
        x : 1D array-like or None, optional
            Horizontal step values corresponding to each coordinate in ``y``.
        where : {'pre', 'mid', 'post'}, default 'pre'
            Placement of horizontal step transitions relative to ``y``.
        **kwargs : Any
            Line styling keyword arguments forwarded to :meth:`plot`.

        Returns
        -------
        Axes
            This axes for chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> layer_km = np.linspace(0.0, 40.0, 9)
        >>> vp = np.array([5.4, 5.8, 6.2, 6.5, 6.8, 7.9, 8.0, 8.1, 8.2])
        >>> fig, ax = plt.subplots(refwidth=3.2, refheight=3.6)
        >>> ax.stepx(layer_km, vp, where="post", color="#1d4ed8", linewidth=2.0)
        >>> ax.format(xlabel="P-wave speed ($v_p$, km/s)", ylabel="Depth ($z$, km)", yreverse=True)
        >>> fig.save("ax_stepx_velocity.svg")
        """
        from . import extra_plots as _extra_plots

        if TYPE_CHECKING:
            self = cast("Axes", self)
        return _extra_plots.stepx(self, y, x=x, where=where, **kwargs)

    def hlines(
        self,
        y: ArrayLike,
        xmin: NumericScalar | ArrayLike,
        xmax: NumericScalar | ArrayLike,
        **kwargs: Any,
    ) -> Axes:
        r"""Draw horizontal line segments at each ``y`` from ``xmin`` to ``xmax``.

        Convenience method delegating to :func:`plotato.extra_plots.hlines`.

        Parameters
        ----------
        y : float or 1D array-like
            Vertical coordinate(s) for each horizontal line segment.
        xmin : float or 1D array-like
            Left x-endpoint(s) broadcastable with ``y``.
        xmax : float or 1D array-like
            Right x-endpoint(s) broadcastable with ``y``.
        **kwargs : Any
            Styling options forwarded to :func:`plotato.extra_plots.hlines`
            (such as ``colors``, ``linestyles``, ``linewidth``, ``alpha``,
            ``negpos``, ``label``).

        Returns
        -------
        Axes
            This axes for chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> y = np.arange(4, dtype=float)
        >>> lo = np.array([0.5, 1.2, 0.9, 1.8])
        >>> hi = np.array([2.4, 3.1, 2.7, 3.9])
        >>> fig, ax = plt.subplots(refwidth=4.2, refheight=2.6)
        >>> ax.hlines(y, lo, hi, colors="#0f766e", linewidth=2.2, label="Interval")
        >>> ax.format(xlabel="Duration ($t$, s)", ylabel="Stage ($k$)")
        >>> fig.save("ax_hlines_intervals.svg")
        """
        from . import extra_plots as _extra_plots

        if TYPE_CHECKING:
            self = cast("Axes", self)
        return _extra_plots.hlines(self, y, xmin, xmax, **kwargs)

    def vlines(
        self,
        x: ArrayLike,
        ymin: NumericScalar | ArrayLike,
        ymax: NumericScalar | ArrayLike,
        **kwargs: Any,
    ) -> Axes:
        r"""Draw vertical line segments at each ``x`` from ``ymin`` to ``ymax``.

        Convenience method delegating to :func:`plotato.extra_plots.vlines`.

        Parameters
        ----------
        x : float or 1D array-like
            Horizontal coordinate(s) for each vertical line segment.
        ymin : float or 1D array-like
            Bottom y-endpoint(s) broadcastable with ``x``.
        ymax : float or 1D array-like
            Top y-endpoint(s) broadcastable with ``x``.
        **kwargs : Any
            Styling options forwarded to :func:`plotato.extra_plots.vlines`
            (such as ``colors``, ``linestyles``, ``linewidth``, ``alpha``,
            ``negpos``, ``label``).

        Returns
        -------
        Axes
            This axes for chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> x = np.array([2.0, 4.5, 7.0, 9.5, 12.0])
        >>> hi = np.array([0.45, 0.92, 0.68, 1.0, 0.54])
        >>> fig, ax = plt.subplots(refwidth=4.4, refheight=2.6)
        >>> ax.vlines(x, 0.0, hi, colors="#1d4ed8", linewidth=2.0)
        >>> ax.format(xlabel="Retention time ($t_R$, min)", ylabel="Peak height ($H$)")
        >>> fig.save("ax_vlines_peaks.svg")
        """
        from . import extra_plots as _extra_plots

        if TYPE_CHECKING:
            self = cast("Axes", self)
        return _extra_plots.vlines(self, x, ymin, ymax, **kwargs)

    def lollipop(self, x: ArrayLike, y: ArrayLike | None = None, **kwargs: Any) -> Axes:
        r"""Draw a vertical lollipop chart with stems from baseline and head markers.

        Convenience method delegating to :func:`plotato.extra_plots.lollipop`.

        Parameters
        ----------
        x : array-like, 2D array, mapping, or DataFrame
            Category positions/labels, or stem values directly when ``y`` is
            ``None``.
        y : array-like, 2D array, mapping, or DataFrame, optional
            Stem heights corresponding to ``x`` (supports 1D or grouped 2D
            inputs).
        **kwargs : Any
            Styling options forwarded to :func:`plotato.extra_plots.lollipop`
            (such as ``baseline``, ``color``, ``linecolor``, ``marker``,
            ``markersize``, ``linewidth``, ``width``).

        Returns
        -------
        Axes
            This axes for chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> metrics = ["R2", "MAE", "RMSE", "Bias", "Skill"]
        >>> vals = np.array([0.89, 0.72, 0.78, 0.65, 0.84])
        >>> fig, ax = plt.subplots(refwidth=4.4, refheight=2.6)
        >>> ax.lollipop(metrics, vals, color="#0f766e", markersize=7.0)
        >>> ax.format(ylabel="Normalized score ($S$)", title="Validation Summary")
        >>> fig.save("ax_lollipop_metrics.svg")
        """
        from . import extra_plots as _extra_plots

        if TYPE_CHECKING:
            self = cast("Axes", self)
        return _extra_plots.lollipop(self, x, y=y, **kwargs)

    def lollipoph(
        self, y: ArrayLike, x: ArrayLike | None = None, **kwargs: Any
    ) -> Axes:
        r"""Draw a horizontal lollipop chart with stems extending along the x-axis.

        Convenience method delegating to :func:`plotato.extra_plots.lollipoph`.

        Parameters
        ----------
        y : array-like, 2D array, mapping, or DataFrame
            Vertical category positions/labels, or stem values when ``x`` is
            ``None``.
        x : array-like, 2D array, mapping, or DataFrame, optional
            Horizontal stem lengths corresponding to ``y``.
        **kwargs : Any
            Styling options forwarded to :func:`plotato.extra_plots.lollipoph`
            (such as ``baseline``, ``color``, ``linecolor``, ``marker``,
            ``markersize``, ``linewidth``).

        Returns
        -------
        Axes
            This axes for chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> pathways = ["Glycolysis", "TCA", "OxPhos", "PPP", "Lipids"]
        >>> nes = np.array([2.1, -1.6, 2.7, 1.3, -1.9])
        >>> fig, ax = plt.subplots(refwidth=4.4, refheight=2.6)
        >>> ax.lollipoph(pathways, nes, baseline=0.0, color="#1d4ed8", markersize=7.0)
        >>> ax.format(xlabel="Normalized enrichment ($\\mathrm{NES}$)")
        >>> fig.save("ax_lollipoph_pathways.svg")
        """
        from . import extra_plots as _extra_plots

        if TYPE_CHECKING:
            self = cast("Axes", self)
        return _extra_plots.lollipoph(self, y, x=x, **kwargs)

    def stairs(self, values: ArrayLike, edges: Any = None, **kwargs: Any) -> Axes:
        r"""Draw a stepwise-constant staircase plot from bin values and edges.

        Convenience method delegating to :func:`plotato.extra_plots.stairs`.

        Parameters
        ----------
        values : 1D array-like
            Bin heights of length ``N`` for each interval.
        edges : 1D array-like or None, optional
            Monotonic bin edges of length ``N + 1`` (defaults to ``0..N``).
        **kwargs : Any
            Styling options forwarded to :func:`plotato.extra_plots.stairs`,
            including ``orientation``, ``baseline``, ``fill``, ``color``,
            ``linewidth``, ``alpha``, and ``label``.

        Returns
        -------
        Axes
            This axes for chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> rng = np.random.default_rng(3)
        >>> counts, edges = np.histogram(rng.normal(5.0, 1.4, size=500), bins=16)
        >>> fig, ax = plt.subplots(refwidth=4.4, refheight=2.6)
        >>> ax.stairs(counts, edges, fill=True, color="#1d4ed8", alpha=0.32)
        >>> ax.format(xlabel="Energy ($E$, MeV)", ylabel="Counts ($N$)")
        >>> fig.save("ax_stairs_counts.svg")
        """
        from . import extra_plots as _extra_plots

        if TYPE_CHECKING:
            self = cast("Axes", self)
        return _extra_plots.stairs(self, values, edges, **kwargs)

    def eventplot(self, positions: ArrayLike, **kwargs: Any) -> Axes:
        r"""Draw identical parallel tick lines at specified event positions.

        Convenience method delegating to :func:`plotato.extra_plots.eventplot`.

        Parameters
        ----------
        positions : 1D array-like or sequence of 1D array-like
            Event timestamps/coordinates for a single series or a sequence of
            parallel series (e.g. spike trains).
        **kwargs : Any
            Options forwarded to :func:`plotato.extra_plots.eventplot`,
            including ``orientation``, ``lineoffsets``, ``linelengths``,
            ``linewidths``, ``colors``, ``linestyles``, ``alpha``, and
            ``label``.

        Returns
        -------
        Axes
            This axes for chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> rng = np.random.default_rng(11)
        >>> trains = [np.sort(rng.uniform(0.0, 5.0, size=18)) for _ in range(3)]
        >>> fig, ax = plt.subplots(refwidth=4.4, refheight=2.4)
        >>> ax.eventplot(trains, lineoffsets=[1.0, 2.0, 3.0], linelengths=0.65)
        >>> ax.format(xlabel="Time ($t$, s)", ylabel="Trial ($k$)")
        >>> fig.save("ax_eventplot_trials.svg")
        """
        from . import extra_plots as _extra_plots

        if TYPE_CHECKING:
            self = cast("Axes", self)
        return _extra_plots.eventplot(self, positions, **kwargs)

    def axline(self, xy1: Any, xy2: Any = None, **kwargs: Any) -> Axes:
        r"""Draw an infinitely extended straight line through ``xy1`` and ``xy2`` or with ``slope``.

        Convenience method delegating to :func:`plotato.extra_plots.axline`.

        Parameters
        ----------
        xy1 : sequence of 2 float
            First anchor point ``(x1, y1)`` in data coordinates.
        xy2 : sequence of 2 float or None, optional
            Second point ``(x2, y2)`` defining the line direction (mutually
            exclusive with ``slope``).
        **kwargs : Any
            Options forwarded to :func:`plotato.extra_plots.axline`, including
            ``slope``, ``color``, ``linewidth``, ``linestyle``, ``alpha``, and
            ``label``.

        Returns
        -------
        Axes
            This axes for chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> x = np.linspace(0.0, 10.0, 30)
        >>> y = 2.1 * x + 0.5
        >>> fig, ax = plt.subplots(refwidth=4.0, refheight=3.0)
        >>> ax.scatter(x, y, s=26.0, color="#0f766e", label="Samples")
        >>> ax.axline((0.0, 0.5), slope=2.1, linestyle="--", color="#dc2626", label="Fit")
        >>> ax.format(xlabel="Input ($x$)", ylabel="Response ($y$)")
        >>> ax.legend(loc="ul")
        >>> fig.save("ax_axline_fit.svg")
        """
        from . import extra_plots as _extra_plots

        if TYPE_CHECKING:
            self = cast("Axes", self)
        return _extra_plots.axline(self, xy1, xy2=xy2, **kwargs)

    def arrow(self, x: float, y: float, dx: float, dy: float, **kwargs: Any) -> Axes:
        r"""Draw a vector arrow from ``(x, y)`` to ``(x + dx, y + dy)``.

        Convenience method delegating to :func:`plotato.extra_plots.arrow`.

        Parameters
        ----------
        x : float
            Arrow tail x-coordinate in data units.
        y : float
            Arrow tail y-coordinate in data units.
        dx : float
            Horizontal displacement from tail to tip.
        dy : float
            Vertical displacement from tail to tip.
        **kwargs : Any
            Styling options forwarded to :func:`plotato.extra_plots.arrow`,
            including ``color``, ``width``, ``head_width``, ``head_length``,
            ``alpha``, and ``label``.

        Returns
        -------
        Axes
            This axes for chaining.

        Examples
        --------
        >>> import plotato as plt
        >>> fig, ax = plt.subplots(refwidth=3.6, refheight=3.4)
        >>> ax.arrow(0.0, 0.0, 1.5, 0.9, color="#0f766e", width=2.0, label="v1")
        >>> ax.arrow(1.5, 0.9, -0.6, 1.2, color="#d97706", width=2.0, label="v2")
        >>> ax.format(xlim=(-0.5, 2.2), ylim=(-0.4, 2.5), xlabel="East ($x$)", ylabel="North ($y$)")
        >>> ax.legend(loc="ul")
        >>> fig.save("ax_arrow_vectors.svg")
        """
        from . import extra_plots as _extra_plots

        if TYPE_CHECKING:
            self = cast("Axes", self)
        return _extra_plots.arrow(self, x, y, dx, dy, **kwargs)
