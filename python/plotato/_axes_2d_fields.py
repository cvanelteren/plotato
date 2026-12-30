"""Heatmap, matrix, barb, triplot, and vector key methods for Plotato Axes."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, TYPE_CHECKING, cast
from ._typing import (
    ArrayLike,
    ColorLike,
    ColorSequence,
    ColormapLike,
    DataContainer,
    GuidePlacement,
    LevelsLike,
    NormLike,
)
import numpy as np
from . import plot_types as _plot_types
from ._axes_helpers import (
    Mappable,
    _coerce_fontsize_pt,
    _parse_mpl_fmt,
)

if TYPE_CHECKING:
    from .axes import Axes


if TYPE_CHECKING:
    from ._typing_protocols import _AxesMixinHost as _MixinBase
else:
    _MixinBase = object


class _Axes2DFieldsMixin(_MixinBase):
    """Heatmap, matrix, barb, triplot, and vector key methods for Plotato Axes."""

    def heatmap(self, data: ArrayLike | DataContainer, **kwargs: Any) -> Mappable:
        r"""Draw a 2D matrix heatmap with optional cell annotations and tick labels.

        Convenience method delegating to :func:`plotato.plot_types.heatmap`
        with automatic WCAG-contrasting cell text and optional colorbar.

        Parameters
        ----------
        data : 2D array-like or DataFrame
            Numeric matrix of shape ``(nrows, ncols)`` to color-map (DataFrame
            index and columns supply default tick labels).
        **kwargs : Any
            Additional options forwarded to :func:`plotato.plot_types.heatmap`,
            including ``xlabels``, ``ylabels``, ``cmap``, ``vmin``, ``vmax``,
            ``annot``, ``fmt``, ``cbar``, ``colorbar``, ``origin``, ``norm``,
            and ``colorbar_kw``.

        Returns
        -------
        Mappable
            Color-mapped heatmap handle usable with ``colorbar(...)``.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> rng = np.random.default_rng(2)
        >>> mat = rng.normal(0.0, 1.0, size=(5, 5))
        >>> corr = np.corrcoef(mat)
        >>> names = ["S1", "S2", "S3", "S4", "S5"]
        >>> fig, ax = plt.subplots(refwidth=3.8, refheight=3.4)
        >>> ax.heatmap(corr, xlabels=names, ylabels=names, cmap="RdBu_r", vmin=-1.0, vmax=1.0, annot=True, cbar=True)
        >>> ax.format(title="Sample Correlation Matrix")
        >>> fig.save("ax_heatmap_corr.svg")
        """
        labels_kw = kwargs.pop("labels_kw", None)
        labels_arg = kwargs.get("labels", None)
        annot_arg = kwargs.get("annot", True)
        want_labels = bool(labels_arg) if labels_arg is not None else bool(annot_arg)
        fmt_arg = kwargs.get("fmt", None)
        annot_fs = float(kwargs.get("annot_fontsize", 7.5))
        eff_alpha = float(kwargs.get("alpha", 1.0))
        origin_arg = str(kwargs.get("origin", "lower")).strip().lower()

        call_kw = dict(kwargs)
        if want_labels:
            call_kw["annot"] = False
            call_kw["labels"] = False
        if TYPE_CHECKING:
            self = cast("Axes", self)
        mappable = _plot_types.heatmap(self, data, **call_kw)
        if want_labels:
            arr = np.asarray(data, dtype=np.float64)
            nrows, ncols = arr.shape
            x_centers = np.arange(ncols, dtype=np.float64)
            y_centers = (
                np.arange(nrows, dtype=np.float64)
                if origin_arg == "lower"
                else np.arange(nrows - 1, -1, -1, dtype=np.float64)
            )
            self._annotate_2d_cells(
                arr,
                x_centers,
                y_centers,
                mappable,
                alpha=eff_alpha,
                fmt=fmt_arg,
                default_fontsize=annot_fs,
                labels=labels_arg if labels_arg is not None else True,
                labels_kw=labels_kw,
            )
        return mappable

    def curved_quiver(
        self, x: ArrayLike, y: ArrayLike, u: ArrayLike, v: ArrayLike, **kwargs: Any
    ) -> object:
        r"""Draw curved streamline-following vector arrows for a 2D flow field.

        Convenience method delegating to :func:`plotato.extra_plots.curved_quiver`
        using 4th-order Runge-Kutta streamline integration.

        Parameters
        ----------
        x : 1D or 2D array-like
            Grid x-coordinates (1D vector or 2D meshgrid) or 1D scattered x
            positions.
        y : 1D or 2D array-like
            Grid y-coordinates (1D vector or 2D meshgrid) or 1D scattered y
            positions.
        u : 1D or 2D array-like
            Horizontal vector component ``u(x, y)``.
        v : 1D or 2D array-like
            Vertical vector component ``v(x, y)`` matching ``u``.
        **kwargs : Any
            Additional options forwarded to
            :func:`plotato.extra_plots.curved_quiver`, including ``density``,
            ``color``, ``C``, ``cmap``, ``linewidth``, ``arrow_size``,
            ``scale``, ``grains``, and ``colorbar``.

        Returns
        -------
        Mappable or Axes
            Color-mapped handle when arrows are colormapped, otherwise this
            :class:`~plotato.axes.Axes`.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> x = np.linspace(-2.0, 2.0, 22)
        >>> y = np.linspace(-2.0, 2.0, 22)
        >>> X, Y = np.meshgrid(x, y)
        >>> U = -Y * np.exp(-0.2 * (X ** 2 + Y ** 2))
        >>> V = X * np.exp(-0.2 * (X ** 2 + Y ** 2))
        >>> fig, ax = plt.subplots(refwidth=3.8, refheight=3.4)
        >>> ax.curved_quiver(X, Y, U, V, C=np.hypot(U, V), cmap="viridis", density=1.1, colorbar=True)
        >>> ax.format(xlabel="East ($x$, m)", ylabel="North ($y$, m)", aspect="equal")
        >>> fig.save("ax_curved_quiver_eddy.svg")
        """
        from . import extra_plots as _extra_plots

        if TYPE_CHECKING:
            self = cast("Axes", self)
        return _extra_plots.curved_quiver(self, x, y, u, v, **kwargs)

    def spy(self, Z: ArrayLike, **kwargs: Any) -> Axes:
        r"""Plot the sparsity pattern of a 2D dense array or SciPy-like sparse matrix.

        Convenience method delegating to :func:`plotato.extra_plots.spy`.

        Parameters
        ----------
        Z : 2D array-like or SciPy-like sparse matrix
            Matrix whose entries with ``abs(val) > precision`` are marked on a
            matrix-indexed grid.
        **kwargs : Any
            Options forwarded to :func:`plotato.extra_plots.spy`, including
            ``precision``, ``markersize``, ``color``, and ``aspect``.

        Returns
        -------
        Axes
            This axes for chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> n = 20
        >>> M = np.eye(n) + np.diag(np.ones(n - 1), 1) + np.diag(np.ones(n - 1), -1)
        >>> fig, ax = plt.subplots(refwidth=3.4, refheight=3.4)
        >>> ax.spy(M, markersize=5.0, color="#0f766e")
        >>> ax.format(xlabel="Column ($j$)", ylabel="Row ($i$)", title="Tridiagonal Matrix")
        >>> fig.save("ax_spy_tridiagonal.svg")
        """
        from . import extra_plots as _extra_plots

        if TYPE_CHECKING:
            self = cast("Axes", self)
        return _extra_plots.spy(self, Z, **kwargs)

    def matshow(self, Z: ArrayLike, **kwargs: Any) -> Mappable:
        r"""Display a 2D matrix as a raster with top-left origin and equal aspect.

        Convenience method delegating to :func:`plotato.extra_plots.matshow`.

        Parameters
        ----------
        Z : 2D array-like
            Numeric 2D matrix of shape ``(nrows, ncols)`` displayed with row
            ``0`` at the top edge.
        **kwargs : Any
            Options forwarded to :func:`plotato.extra_plots.matshow`, including
            ``cmap``, ``vmin``, ``vmax``, ``aspect``, and ``colorbar``.

        Returns
        -------
        Mappable
            Color-mapped handle returned by :meth:`imshow`.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> i = np.arange(12, dtype=float)
        >>> K = np.exp(-0.15 * (i[:, None] - i[None, :]) ** 2)
        >>> fig, ax = plt.subplots(refwidth=3.6, refheight=3.4)
        >>> ax.matshow(K, cmap="viridis", colorbar=True)
        >>> ax.format(xlabel="Column ($j$)", ylabel="Row ($i$)", title="Gaussian Kernel Matrix")
        >>> fig.save("ax_matshow_kernel.svg")
        """
        from . import extra_plots as _extra_plots

        if TYPE_CHECKING:
            self = cast("Axes", self)
        return _extra_plots.matshow(self, Z, **kwargs)

    def triplot(
        self, *args: Any, data: ArrayLike | DataContainer | None = None, **kwargs: Any
    ) -> Axes:
        r"""Draw an unstructured 2D triangular mesh wireframe.

        Accepts ``(x, y[, triangles[, fmt]])`` or a triangulation object
        exposing ``.x``, ``.y``, and ``.triangles``, automatically computing a
        Delaunay triangulation when ``triangles`` is omitted.

        Parameters
        ----------
        *args : Any
            Positional ``(x, y[, triangles[, fmt]])`` vertex arrays and
            optional connectivity/format string, or ``(triangulation[, fmt])``.
        data : DataFrame or mapping of str to array-like, optional
            Optional container resolving string keys for ``x`` and ``y``.
        **kwargs : Any
            Wireframe styling options forwarded to
            :func:`plotato.extra_plots.triplot`, including ``color``,
            ``linewidth``, ``alpha``, ``linestyle``, and ``label``.

        Returns
        -------
        Axes
            This axes for chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> rng = np.random.default_rng(7)
        >>> theta = np.linspace(0.0, 2.0 * np.pi, 14, endpoint=False)
        >>> x = np.concatenate([np.cos(theta), rng.uniform(-0.6, 0.6, 14)])
        >>> y = np.concatenate([np.sin(theta), rng.uniform(-0.6, 0.6, 14)])
        >>> fig, ax = plt.subplots(refwidth=3.6, refheight=3.6)
        >>> ax.triplot(x, y, color="#1d4ed8", linewidth=0.8)
        >>> ax.format(xlabel="Coordinate ($x$)", ylabel="Coordinate ($y$)", aspect="equal")
        >>> fig.save("ax_triplot_mesh.svg")
        """
        from . import extra_plots as _extra_plots

        eff_args = list(args)
        if data is not None and isinstance(data, Mapping):
            eff_args = [
                data[a] if (isinstance(a, str) and a in data) else a for a in eff_args
            ]
        elif (
            data is not None
            and hasattr(data, "__getitem__")
            and hasattr(data, "__contains__")
        ):
            data_any: Any = data
            eff_args = [
                data_any[a] if (isinstance(a, str) and a in data_any) else a
                for a in eff_args
            ]

        x = None
        y = None
        triangles = kwargs.pop("triangles", None)
        fmt: str | None = None

        if (
            len(eff_args) >= 1
            and hasattr(eff_args[0], "x")
            and hasattr(eff_args[0], "y")
            and hasattr(eff_args[0], "triangles")
        ):
            tri_obj = eff_args[0]
            x = getattr(tri_obj, "x")
            y = getattr(tri_obj, "y")
            triangles = getattr(tri_obj, "triangles")
            if len(eff_args) >= 2 and isinstance(eff_args[1], str):
                fmt = eff_args[1]
        elif len(eff_args) == 2:
            x, y = eff_args[0], eff_args[1]
        elif len(eff_args) == 3:
            x, y = eff_args[0], eff_args[1]
            if isinstance(eff_args[2], str):
                fmt = eff_args[2]
            else:
                triangles = eff_args[2]
        elif len(eff_args) >= 4:
            x, y, triangles = eff_args[0], eff_args[1], eff_args[2]
            if isinstance(eff_args[3], str):
                fmt = eff_args[3]
        else:
            raise TypeError(
                f"triplot() expected (x, y, ...) or (triangulation, ...), got {len(eff_args)} args"
            )

        if fmt is not None:
            f_col, f_mk, f_ls = _parse_mpl_fmt(fmt)
            if f_col is not None and "color" not in kwargs and "c" not in kwargs:
                kwargs["color"] = f_col
            if f_mk is not None and "marker" not in kwargs:
                kwargs["marker"] = f_mk
            if f_ls is not None and "linestyle" not in kwargs and "ls" not in kwargs:
                kwargs["linestyle"] = f_ls

        if TYPE_CHECKING:
            self = cast("Axes", self)
        return _extra_plots.triplot(self, x, y, triangles, **kwargs)

    def clabel(self, cs: Any = None, **kwargs: Any) -> Axes:
        r"""Place inline numeric labels along computed contour isolines.

        Works with both Cartesian contours (:meth:`contour` / :meth:`contourf`)
        and unstructured triangular contours (:meth:`tricontour` /
        :meth:`tricontourf`), delegating to :func:`plotato.extra_plots.clabel`.

        Parameters
        ----------
        cs : Mappable, tuple of (X, Y, Z), or None, optional
            Contour mappable returned by ``contour`` / ``tricontour``, an
            explicit ``(X, Y, Z)`` tuple, or ``None`` to label the most recent
            contour layer on this axes.
        **kwargs : Any
            Labeling options forwarded to :func:`plotato.extra_plots.clabel`,
            including ``levels``, ``fmt``, ``fontsize``, ``colors``, ``color``,
            ``inline``, ``inline_spacing``, and ``border``.

        Returns
        -------
        Axes
            This axes for chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> x = np.linspace(-2.5, 2.5, 48)
        >>> y = np.linspace(-2.5, 2.5, 48)
        >>> X, Y = np.meshgrid(x, y)
        >>> Z = np.exp(-0.4 * (X ** 2 + Y ** 2))
        >>> fig, ax = plt.subplots(refwidth=3.8, refheight=3.4)
        >>> cs = ax.contour(X, Y, Z, levels=6, cmap="viridis")
        >>> ax.clabel(cs, fmt="{:.2f}", fontsize=7.5)
        >>> ax.format(xlabel="Position ($x$, m)", ylabel="Position ($y$, m)")
        >>> fig.save("ax_clabel_gaussian.svg")
        """
        from . import extra_plots as _extra_plots

        target = (
            cs
            if cs is not None
            else (
                self._last_contour_data
                if self._last_contour_data is not None
                else self._last_tricontour_data
            )
        )
        kw = dict(kwargs)
        kw.pop("weight", None)
        kw.pop("fontweight", None)
        if "size" in kw and "fontsize" not in kw:
            kw["fontsize"] = kw.pop("size")
        else:
            kw.pop("size", None)
        if "fontsize" in kw and isinstance(kw["fontsize"], str):
            kw["fontsize"] = _coerce_fontsize_pt(kw["fontsize"])
        if TYPE_CHECKING:
            self = cast("Axes", self)
        return _extra_plots.clabel(self, target, **kw)

    def quiverkey(self, *args: Any, **kwargs: Any) -> Axes:
        r"""Draw a calibrated reference quiver arrow and magnitude label key on the axes.

        Supports both ``ax.quiverkey(X, Y, U, label, ...)`` and Matplotlib's
        5-argument form ``ax.quiverkey(Q, X, Y, U, label, ...)``.

        Parameters
        ----------
        *args : Any
            Either ``(X, Y, U, label)`` or ``(Q, X, Y, U, label)`` specifying
            the anchor position ``(X, Y)``, reference vector speed ``U``, and
            descriptive text ``label``.
        **kwargs : Any
            Options forwarded to :func:`plotato.extra_plots.quiverkey`,
            including ``coordinates``, ``color``, ``angle``, ``labelpos``,
            ``fontproperties``, and ``scale``.

        Returns
        -------
        Axes
            This axes for chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> x = np.linspace(0.0, 5.0, 9)
        >>> y = np.linspace(0.0, 4.0, 7)
        >>> X, Y = np.meshgrid(x, y)
        >>> U = 6.0 + np.cos(X)
        >>> V = 1.5 * np.sin(Y)
        >>> fig, ax = plt.subplots(refwidth=4.4, refheight=3.0)
        >>> q = ax.quiver(X, Y, U, V, color="#0f172a")
        >>> ax.quiverkey(q, 0.80, 0.92, 6.0, "6 m/s", labelpos="E")
        >>> ax.format(xlabel="East ($x$, km)", ylabel="North ($y$, km)")
        >>> fig.save("ax_quiverkey_wind.svg")
        """
        from . import extra_plots as _extra_plots

        if len(args) == 5:
            _, x_pos, y_pos, u_val, label = args
            if TYPE_CHECKING:
                self = cast("Axes", self)
            return _extra_plots.quiverkey(self, x_pos, y_pos, u_val, label, **kwargs)
        if TYPE_CHECKING:
            self = cast("Axes", self)
        return _extra_plots.quiverkey(self, *args, **kwargs)

    def barbs(
        self,
        *args: object,
        color: str | None = None,
        c: ColorLike | ColorSequence | None = None,
        cmap: ColormapLike | None = None,
        colormap: ColormapLike | None = None,
        cmap_kw: dict[str, object] | None = None,
        norm: NormLike | None = None,
        norm_kw: dict[str, object] | None = None,
        levels: LevelsLike | None = None,
        values: LevelsLike | None = None,
        discrete: bool | None = None,
        vmin: float | None = None,
        vmax: float | None = None,
        vcenter: float | None = None,
        robust: bool | float | tuple[float, float] | None = None,
        symmetric: bool = False,
        positive: bool = False,
        negative: bool = False,
        nozero: bool = False,
        extend: str | None = None,
        length: float = 14.0,
        length_pt: float | None = None,
        linewidth: float | None = None,
        lw: float | None = None,
        barb_increments: Mapping[str, float] | tuple[float, float, float] | None = None,
        increments: Mapping[str, float] | tuple[float, float, float] | None = None,
        flip_barb: bool | Any = None,
        alpha: float = 1.0,
        label: str | None = None,
        zorder: int | None = None,
        colorbar: GuidePlacement | None = None,
        colorbar_kw: dict[str, object] | None = None,
        legend: GuidePlacement | None = None,
        legend_kw: dict[str, object] | None = None,
    ) -> Mappable | Axes:
        r"""Plot WMO meteorological wind barbs with optional color-mapping and hemisphere auto-flip.

        Draws standard meteorological staff-and-feather wind barbs encoding
        half-barbs, full-barbs, and pennants (default WMO 5 / 10 / 50 knots).
        On geographic axes, feather orientation flips automatically for
        Southern Hemisphere latitudes unless explicitly overridden.

        Parameters
        ----------
        *args : Any
            Positional ``(U, V)``, ``(U, V, C)``, ``(X, Y, U, V)``, or
            ``(X, Y, U, V, C)`` grid coordinates, wind components, and optional
            scalar color field.
        color : str or None, optional
            Uniform barb stroke color (ignored when color-mapping).
        c : array-like of float or str or None, optional
            Scalar array mapped via ``cmap``, or uniform color string.
        cmap : str, Colormap, or None, optional
            Colormap mapping ``c`` (or wind speed) to barb colors.
        colormap : str, Colormap, or None, optional
            Long alias for ``cmap`` specifying the colormap.
        cmap_kw : dict of str to Any or None, optional
            Keyword arguments forwarded to :class:`~plotato.colors.Colormap`.
        norm : Normalize, str, or None, optional
            Color normalizer instance or name applied to barb scalars.
        norm_kw : dict of str to Any or None, optional
            Keyword arguments forwarded when building a named ``norm``.
        levels : int, sequence of float, or None, optional
            Discrete color level count or explicit monotonic level boundaries.
        values : sequence of float or None, optional
            UltraPlot alias for discrete color level centers.
        discrete : bool or None, optional
            Whether to quantize barb colors into discrete bands.
        vmin : float or None, optional
            Lower normalization bound for barb scalars.
        vmax : float or None, optional
            Upper normalization bound for barb scalars.
        vcenter : float or None, optional
            Diverging center value for two-slope normalization.
        robust : bool, float, or tuple of (float, float) or None, optional
            Compute color limits from robust percentiles.
        symmetric : bool, default False
            Center color limits symmetrically around zero or ``vcenter``.
        positive : bool, default False
            Constrain auto-computed color limits to non-negative values.
        negative : bool, default False
            Constrain auto-computed color limits to non-positive values.
        nozero : bool, default False
            Exclude zero from auto-generated discrete levels.
        extend : {'neither', 'min', 'max', 'both'} or None, optional
            Out-of-range colorbar extension arrows.
        length : float, default 14.0
            Total wind barb staff length in points.
        length_pt : float or None, optional
            Explicit staff length in points overriding ``length``.
        linewidth : float or None, optional
            Barb stroke width in points.
        lw : float or None, optional
            Short alias for ``linewidth`` in points.
        barb_increments : mapping of str to float or tuple of (float, float, float), optional
            Custom ``{'half': 5, 'full': 10, 'flag': 50}`` mapping or
            ``(half, full, flag)`` tuple defining speed increments.
        increments : mapping of str to float or tuple of (float, float, float), optional
            Short alias for ``barb_increments``.
        flip_barb : bool or array-like of bool or None, optional
            Override feather side per barb (auto-flipped for ``lat < 0`` on
            geographic axes when ``None``).
        alpha : float, default 1.0
            Opacity of wind barbs in ``[0, 1]``.
        label : str or None, optional
            Optional legend label for the wind barb layer.
        zorder : int or None, optional
            Drawing order relative to other artists.
        colorbar : bool, str, or None, optional
            If truthy (or location string like ``'r'``), attach a colorbar when
            color-mapped.
        colorbar_kw : dict of str to Any or None, optional
            Keyword arguments forwarded to ``self.colorbar()``.
        legend : bool, str, or None, optional
            If truthy (or location string like ``'ur'``), attach an axes legend.
        legend_kw : dict of str to Any or None, optional
            Keyword arguments forwarded to ``self.legend()``.

        Returns
        -------
        Mappable or Axes
            :class:`~plotato.axes.Mappable` when color-mapped, otherwise this
            :class:`~plotato.axes.Axes`.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> x = np.linspace(0.0, 10.0, 8)
        >>> y = np.linspace(0.0, 8.0, 6)
        >>> X, Y = np.meshgrid(x, y)
        >>> U = 15.0 + 10.0 * np.sin(0.5 * Y)
        >>> V = 8.0 * np.cos(0.4 * X)
        >>> speed = np.hypot(U, V)
        >>> fig, ax = plt.subplots(refwidth=4.4, refheight=3.0)
        >>> ax.barbs(X, Y, U, V, speed, cmap="viridis", colorbar="r",
        ...          colorbar_kw={"label": "Wind speed ($V$, kt)"})
        >>> ax.format(xlabel="East ($x$, km)", ylabel="North ($y$, km)")
        >>> fig.save("barbs_wind_field.svg")
        """
        c_arr: object = None
        if len(args) in (2, 3):
            u = np.asarray(args[0], dtype=np.float64)
            v = np.asarray(args[1], dtype=np.float64)
            if len(args) == 3:
                c_arr = args[2]
            if u.ndim == 2:
                nrows, ncols = u.shape
                x, y = np.meshgrid(
                    np.arange(ncols, dtype=np.float64),
                    np.arange(nrows, dtype=np.float64),
                )
            else:
                x = np.arange(u.size, dtype=np.float64)
                y = np.zeros_like(x)
        elif len(args) in (4, 5):
            x = np.asarray(args[0], dtype=np.float64)
            y = np.asarray(args[1], dtype=np.float64)
            u = np.asarray(args[2], dtype=np.float64)
            v = np.asarray(args[3], dtype=np.float64)
            if len(args) == 5:
                c_arr = args[4]
            if x.ndim == 1 and y.ndim == 1 and u.ndim == 2:
                if u.shape == (y.size, x.size):
                    x, y = np.meshgrid(x, y)
        else:
            raise TypeError(
                "barbs() expects (U, V), (U, V, C), (X, Y, U, V), or (X, Y, U, V, C)"
            )

        resolved_color: str | None = color
        if c_arr is None and c is not None:
            if isinstance(c, str):
                if resolved_color is None:
                    resolved_color = c
            else:
                c_arr = c

        raw_inc = barb_increments if barb_increments is not None else increments
        resolved_inc: tuple[float, float, float] | None = None
        if raw_inc is not None:
            if isinstance(raw_inc, Mapping):
                half_v = float(raw_inc.get("half", 5.0))
                full_v = float(raw_inc.get("full", 10.0))
                flag_v = float(raw_inc.get("flag", 50.0))
                resolved_inc = (half_v, full_v, flag_v)
            else:
                inc_seq = tuple(float(val) for val in raw_inc)
                if len(inc_seq) != 3:
                    raise ValueError(
                        "barbs() barb_increments must be a dict or 3-tuple (half, full, flag)"
                    )
                resolved_inc = (inc_seq[0], inc_seq[1], inc_seq[2])

        resolved_flip: object = None
        if flip_barb is not None:
            if isinstance(flip_barb, (bool, np.bool_)):
                resolved_flip = bool(flip_barb)
            else:
                resolved_flip = np.asarray(flip_barb, dtype=np.float64)

        raw_cmap = cmap if cmap is not None else colormap
        mappable: Mappable | None = None
        resolved_c_values: np.ndarray | None = None
        resolved_cmap: str | None = None
        if c_arr is not None or raw_cmap is not None or cmap_kw:
            if c_arr is not None:
                resolved_c_values = np.asarray(c_arr, dtype=np.float64)
                scalar_field = resolved_c_values.ravel()
            else:
                scalar_field = np.hypot(u, v).ravel()
            mappable = self._resolve_2d_style(
                scalar_field,
                cmap=raw_cmap,
                cmap_kw=cmap_kw,
                norm=norm,
                norm_kw=norm_kw,
                levels=levels,
                values_centers=values,
                discrete=discrete,
                vmin=vmin,
                vmax=vmax,
                vcenter=vcenter,
                robust=robust,
                symmetric=symmetric,
                positive=positive,
                negative=negative,
                nozero=nozero,
                extend=extend,
                default_discrete=False,
            )
            resolved_cmap = mappable.colormap if mappable is not None else None

        resolved_len = float(length_pt) if length_pt is not None else float(length)
        self._handle.add_barbs(
            self._id,
            x,
            y,
            u,
            v,
            color=resolved_color,
            length_pt=resolved_len,
            linewidth=linewidth if linewidth is not None else lw,
            alpha=float(alpha),
            label=label,
            zorder=zorder,
            increments=resolved_inc,
            flip_barb=resolved_flip,
            c_values=resolved_c_values,
            colormap=resolved_cmap,
            vmin=float(mappable.vmin) if mappable is not None else vmin,
            vmax=float(mappable.vmax) if mappable is not None else vmax,
        )
        self._maybe_add_guides(
            mappable,
            colorbar=colorbar,
            colorbar_kw=colorbar_kw,
            legend=legend,
            legend_kw=legend_kw,
        )
        if mappable is not None:
            return mappable
        return cast("Axes", self)
