"""Hexagonal binning and streamline plotting methods for Plotato Axes."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, TYPE_CHECKING, cast
from ._typing import LocatorLike
from ._typing import (
    ArrayLike,
    ColormapLike,
    DataContainer,
    DataKeyOrArray,
    GuidePlacement,
    LevelsLike,
    NormLike,
)
import numpy as np
from ._axes_helpers import (
    Mappable,
    _coerce_zorder,
    _unwrap_plotato_spec,
)
from .colors import rgba_to_hex
from .data import extract_xy, to_numeric_or_categorical
from .scales import Norm as _resolve_norm

if TYPE_CHECKING:
    from .axes import Axes


if TYPE_CHECKING:
    from ._typing_protocols import _AxesMixinHost as _MixinBase
else:
    _MixinBase = object


class _Axes2DHexbinMixin(_MixinBase):
    """Hexagonal binning and streamline plotting methods for Plotato Axes."""

    def hexbin(
        self,
        x: DataKeyOrArray | None = None,
        y: DataKeyOrArray | None = None,
        *,
        data: DataContainer | None = None,
        gridsize: int = 20,
        cmap: ColormapLike | None = None,
        colormap: ColormapLike | None = None,
        cmap_kw: dict[str, object] | None = None,
        vmin: float | None = None,
        vmax: float | None = None,
        vcenter: float | None = None,
        norm: NormLike | None = None,
        norm_kw: dict[str, object] | None = None,
        levels: LevelsLike | None = None,
        values: LevelsLike | None = None,
        discrete: bool | None = None,
        robust: bool | float | tuple[float, float] | None = None,
        symmetric: bool = False,
        positive: bool = False,
        negative: bool = False,
        nozero: bool = False,
        extend: str | None = None,
        alpha: float | None = 1.0,
        label: str | None = None,
        zorder: float | None = None,
        colorbar: GuidePlacement | None = None,
        colorbar_kw: dict[str, object] | None = None,
        legend: GuidePlacement | None = None,
        legend_kw: dict[str, object] | None = None,
        locator: LocatorLike | None = None,
        locator_kw: dict[str, object] | None = None,
        **extra_kwargs: object,
    ) -> Mappable:
        r"""Draw a 2D hexagonal binning density plot and return a ``Mappable``.

        Aggregates scattered ``(x, y)`` observations into a regular hexagonal
        tiling of resolution ``gridsize`` and renders each non-empty hexagon
        colored by its point count through ``cmap`` and ``norm``.

        Parameters
        ----------
        x : 1D array-like, str, or None, optional
            Sample x-coordinates (or column name when ``data`` is supplied).
        y : 1D array-like, str, or None, optional
            Sample y-coordinates matching ``x`` (or column name in ``data``).
        data : DataFrame or mapping of str to array-like, optional
            Tabular container resolving column names for ``x`` and ``y``.
        gridsize : int, default 20
            Number of hexagons across the horizontal data span.
        cmap : str, Colormap, or None, optional
            Colormap name or :class:`~plotato.colors.Colormap` instance.
        colormap : str, Colormap, or None, optional
            Long alias for ``cmap`` specifying the colormap.
        cmap_kw : dict of str to Any or None, optional
            Keyword arguments forwarded to :class:`~plotato.colors.Colormap`.
        vmin : float or None, optional
            Lower normalization bound for hexagonal bin counts.
        vmax : float or None, optional
            Upper normalization bound for hexagonal bin counts.
        vcenter : float or None, optional
            Diverging center value for two-slope normalization.
        norm : Normalize, str, or None, optional
            Color normalizer instance or name (e.g. ``'log'``, ``LogNorm``).
        norm_kw : dict of str to Any or None, optional
            Keyword arguments forwarded when building a named ``norm``.
        levels : int, sequence of float, or None, optional
            Discrete color level count or explicit monotonic level boundaries.
        values : sequence of float or None, optional
            UltraPlot alias for discrete color level centers.
        discrete : bool or None, optional
            Whether to quantize bin colors into discrete bands.
        robust : bool, float, or tuple of (float, float) or None, optional
            Compute color limits from robust percentiles.
        symmetric : bool, default False
            Center color limits symmetrically around zero or ``vcenter``.
        positive : bool, default False
            Constrain auto-computed color limits to non-negative values.
        negative : bool, default False
            Constrain auto-computed color limits to non-positive values.
        nozero : bool, default False
            Omit zero from auto-generated discrete levels.
        extend : {'neither', 'min', 'max', 'both'} or None, optional
            Out-of-range colorbar extension arrows.
        alpha : float or None, default 1.0
            Hexagon fill opacity in ``[0, 1]``.
        label : str or None, optional
            Optional legend label for the hexbin layer.
        zorder : int or None, optional
            Drawing order relative to other artists.
        colorbar : bool, str, or None, optional
            If truthy (or location string like ``'r'``), attach a colorbar.
        colorbar_kw : dict of str to Any or None, optional
            Keyword arguments forwarded to ``self.colorbar()``.
        legend : bool, str, or None, optional
            If truthy (or location string like ``'ur'``), attach an axes legend.
        legend_kw : dict of str to Any or None, optional
            Keyword arguments forwarded to ``self.legend()``.
        locator : Locator or str or None, optional
            Optional tick/level locator controlling discrete colorbar ticks.
        locator_kw : dict of str to Any or None, optional
            Keyword arguments forwarded when building ``locator``.
        **extra_kwargs : Any
            Additional hexagonal binning styling keyword arguments.

        Returns
        -------
        Mappable
            Color-mapped handle usable with ``colorbar(...)``.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> rng = np.random.default_rng(5)
        >>> x = rng.normal(0.0, 1.1, size=3000)
        >>> y = 0.5 * x + rng.normal(0.0, 0.9, size=3000)
        >>> fig, ax = plt.subplots(refwidth=4.0, refheight=3.4)
        >>> m = ax.hexbin(x, y, gridsize=22, cmap="inferno", colorbar="r",
        ...               colorbar_kw={"label": "Bin count ($N$)"})
        >>> ax.format(xlabel="Coordinate ($x$)", ylabel="Coordinate ($y$)")
        >>> fig.save("hexbin_density.svg")
        """
        _is_explicit_seq_levels = levels is not None and not isinstance(
            levels, (int, float, np.number, bool)
        )
        if _is_explicit_seq_levels and any(
            v is not None and v is not False
            for v in (symmetric, positive, negative, nozero, locator, locator_kw)
        ):
            import warnings as _warnings

            _warnings.warn(
                "Ignoring level-generation arguments because explicit 'levels' were provided.",
                UserWarning,
                stacklevel=2,
            )
        gx, gy = extract_xy(data=data, x=x, y=y)
        if gx is None or gy is None:
            raise ValueError("hexbin() requires x and y data")
        x_num, x_cats, x_dt = to_numeric_or_categorical(gx)
        y_num, y_cats, y_dt = to_numeric_or_categorical(gy)
        self._apply_auto_axis_types(x_cats, y_cats, x_dt, y_dt)

        raw_cmap = cmap if cmap is not None else colormap
        resolved_cmap = self._register_cmap(raw_cmap, cmap_kw=cmap_kw)
        eff_norm: object = norm
        if eff_norm is not None and norm_kw:
            eff_norm = _resolve_norm(eff_norm, **norm_kw)
        elif isinstance(eff_norm, str):
            eff_norm = _resolve_norm(eff_norm)
        vmin, vmax = self._apply_norm_and_bounds(eff_norm, vmin, vmax)
        eff_vmin, eff_vmax = self._handle.add_hexbin(
            self._id,
            x_num,
            y_num,
            gridsize=int(gridsize),
            colormap=resolved_cmap,
            vmin=vmin,
            vmax=vmax,
            norm=_unwrap_plotato_spec(eff_norm) if eff_norm is not None else None,
            alpha=1.0 if alpha is None else float(alpha),
            label=label,
            zorder=_coerce_zorder(zorder),
        )
        mappable = self._resolve_2d_style(
            np.array([eff_vmin, eff_vmax], dtype=np.float64),
            cmap=resolved_cmap,
            norm=eff_norm,
            levels=levels,
            values_centers=values,
            discrete=discrete,
            vmin=vmin if vmin is not None else eff_vmin,
            vmax=vmax if vmax is not None else eff_vmax,
            vcenter=vcenter,
            robust=robust,
            symmetric=symmetric,
            positive=positive,
            negative=negative,
            nozero=nozero,
            extend=extend,
            default_discrete=False,
        )
        self._maybe_add_guides(
            mappable,
            colorbar=colorbar,
            colorbar_kw=colorbar_kw,
            legend=legend,
            legend_kw=legend_kw,
        )
        return mappable

    def streamplot(
        self,
        *args: Any,
        x: ArrayLike | None = None,
        y: ArrayLike | None = None,
        u: ArrayLike | None = None,
        v: ArrayLike | None = None,
        density: float | Sequence[float] = 1.0,
        linewidth: float | tuple[float, float] | Any = None,
        lw: float | tuple[float, float] | Any = None,
        vary_linewidth: bool = False,
        linewidth_range: tuple[float, float] | None = None,
        color: str | None = None,
        c: str | None = None,
        cmap: ColormapLike | None = None,
        colormap: ColormapLike | None = None,
        cmap_kw: dict[str, object] | None = None,
        vmin: float | None = None,
        vmax: float | None = None,
        vcenter: float | None = None,
        norm: NormLike | None = None,
        norm_kw: dict[str, object] | None = None,
        levels: LevelsLike | None = None,
        values: LevelsLike | None = None,
        discrete: bool | None = None,
        robust: bool | float | tuple[float, float] | None = None,
        symmetric: bool = False,
        positive: bool = False,
        negative: bool = False,
        nozero: bool = False,
        extend: str | None = None,
        arrowsize: float | None = None,
        arrow_size: float = 4.0,
        alpha: float = 1.0,
        label: str | None = None,
        zorder: float | None = None,
        colorbar: GuidePlacement | None = None,
        colorbar_kw: dict[str, object] | None = None,
        legend: GuidePlacement | None = None,
        legend_kw: dict[str, object] | None = None,
    ) -> Mappable | Axes:
        r"""Draw continuous streamlines of a 2D vector field ``(u, v)``.

        Integrates streamlines across a regular 2D grid with automatic density
        spacing and tangent arrowheads. On geographic axes, integrates
        pole-safely via 4th-order Runge-Kutta (RK4) on the unit sphere with
        antimeridian and pole continuity.

        Parameters
        ----------
        *args : Any
            Positional ``(u, v)`` or ``(x, y, u, v)`` regular grid coordinate
            and velocity component arrays.
        x : 1D or 2D array-like or None, optional
            Grid x-coordinates (1D of length ``Nx`` or 2D meshgrid).
        y : 1D or 2D array-like or None, optional
            Grid y-coordinates (1D of length ``Ny`` or 2D meshgrid).
        u : 2D array-like or None, optional
            Horizontal velocity component ``u(y, x)``.
        v : 2D array-like or None, optional
            Vertical velocity component ``v(y, x)`` matching ``u.shape``.
        density : float or sequence of (float, float), default 1.0
            Streamline seeding density multiplier (scalar or ``(dx, dy)`` pair)
            controlling horizontal and vertical curve spacing.
        linewidth : float, tuple of (float, float), or 2D array-like, optional
            Uniform stroke width in points, ``(min_lw, max_lw)`` range scaled
            by speed, or 2D array matching ``u.shape``.
        lw : float, tuple of (float, float), or 2D array-like, optional
            Short alias for ``linewidth`` specifying streamline thickness.
        vary_linewidth : bool, default False
            If ``True``, modulate streamline stroke width smoothly by local
            flow speed.
        linewidth_range : tuple of (float, float) or None, optional
            Explicit ``(min_lw, max_lw)`` point range used when
            ``vary_linewidth=True``.
        color : str or None, optional
            Uniform streamline stroke color (ignored when ``cmap`` is used).
        c : str or None, optional
            Short alias for ``color``.
        cmap : str, Colormap, or None, optional
            Colormap coloring streamlines by local flow speed.
        colormap : str, Colormap, or None, optional
            Long alias for ``cmap`` specifying the colormap.
        cmap_kw : dict of str to Any or None, optional
            Keyword arguments forwarded to :class:`~plotato.colors.Colormap`.
        vmin : float or None, optional
            Lower speed normalization bound when color-mapping.
        vmax : float or None, optional
            Upper speed normalization bound when color-mapping.
        vcenter : float or None, optional
            Diverging midpoint for two-slope speed normalization.
        norm : Normalize, str, or None, optional
            Color normalizer instance or name applied to flow speeds.
        norm_kw : dict of str to Any or None, optional
            Keyword arguments forwarded when building a named ``norm``.
        levels : int, sequence of float, or None, optional
            Discrete color level count or explicit monotonic thresholds.
        values : sequence of float or None, optional
            UltraPlot alias for discrete color level centers.
        discrete : bool or None, optional
            Whether to quantize streamline speed colors into discrete bands.
        robust : bool, float, or tuple of (float, float) or None, optional
            Derive speed color limits from robust percentiles.
        symmetric : bool, default False
            Center color limits symmetrically around zero or ``vcenter``.
        positive : bool, default False
            Constrain color limits to non-negative speeds.
        negative : bool, default False
            Constrain color limits to non-positive values.
        nozero : bool, default False
            Omit zero from auto-generated discrete levels.
        extend : {'neither', 'min', 'max', 'both'} or None, optional
            Out-of-range colorbar extension arrows.
        arrowsize : float or None, optional
            Matplotlib-style alias overriding ``arrow_size``.
        arrow_size : float, default 4.0
            Direction arrowhead size in points along streamlines.
        alpha : float, default 1.0
            Streamline opacity in ``[0, 1]``.
        label : str or None, optional
            Optional legend label for the streamline layer.
        zorder : int or None, optional
            Drawing order relative to other artists.
        colorbar : bool, str, or None, optional
            If truthy (or location string like ``'r'``), attach a colorbar when
            streamlines are color-mapped.
        colorbar_kw : dict of str to Any or None, optional
            Keyword arguments forwarded to ``self.colorbar()``.
        legend : bool, str, or None, optional
            If truthy (or location string like ``'ur'``), attach an axes legend.
        legend_kw : dict of str to Any or None, optional
            Keyword arguments forwarded to ``self.legend()``.

        Returns
        -------
        Mappable or Axes
            :class:`~plotato.axes.Mappable` when colored by ``cmap``, otherwise
            this :class:`~plotato.axes.Axes`.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> x = np.linspace(-2.5, 2.5, 32)
        >>> y = np.linspace(-2.5, 2.5, 32)
        >>> X, Y = np.meshgrid(x, y)
        >>> U = -1.0 - X ** 2 + Y
        >>> V = 1.0 + X - Y ** 2
        >>> fig, ax = plt.subplots(refwidth=4.0, refheight=3.4)
        >>> ax.streamplot(X, Y, U, V, density=1.1, cmap="viridis", vary_linewidth=True, colorbar="r",
        ...               colorbar_kw={"label": "Flow speed ($|\\mathbf{u}|$)"})
        >>> ax.format(xlabel="Position ($x$)", ylabel="Position ($y$)")
        >>> fig.save("streamplot_phase_portrait.svg")
        """
        if len(args) == 2:
            u, v = args[0], args[1]
        elif len(args) == 4:
            x, y, u, v = args[0], args[1], args[2], args[3]
        elif len(args) != 0 or u is None or v is None:
            raise TypeError("streamplot() expects (U, V) or (X, Y, U, V)")

        u_arr = np.asarray(u, dtype=np.float64)
        v_arr = np.asarray(v, dtype=np.float64)
        if x is None:
            x_arr = np.arange(u_arr.shape[1], dtype=np.float64)
        else:
            x_arr = np.asarray(x, dtype=np.float64)
        if y is None:
            y_arr = np.arange(u_arr.shape[0], dtype=np.float64)
        else:
            y_arr = np.asarray(y, dtype=np.float64)
        raw_cmap = cmap if cmap is not None else colormap
        raw_color = color if color is not None else c
        resolved_color: str | None = None
        color_field: np.ndarray | None = None
        if raw_color is not None:
            if isinstance(raw_color, str):
                resolved_color = raw_color
            elif isinstance(raw_color, (tuple, list)) and len(raw_color) in (3, 4):
                rc_seq: Any = raw_color
                if all(isinstance(v, (int, float, np.number)) for v in rc_seq):
                    resolved_color = rgba_to_hex(
                        tuple(float(v) for v in rc_seq),
                        include_alpha=(len(rc_seq) == 4),
                    )
            else:
                color_field = np.asarray(raw_color, dtype=np.float64)

        raw_lw = linewidth if linewidth is not None else lw
        resolved_lw: float | None = None
        resolved_lw_range: tuple[float, float] | None = (
            (float(linewidth_range[0]), float(linewidth_range[1]))
            if linewidth_range is not None
            else None
        )
        resolved_lw_field: np.ndarray | None = None
        if raw_lw is not None:
            if isinstance(raw_lw, (int, float, np.number)):
                resolved_lw = float(raw_lw)
            elif (
                isinstance(raw_lw, tuple)
                and len(raw_lw) == 2
                and all(isinstance(val, (int, float, np.number)) for val in raw_lw)
            ):
                resolved_lw_range = (float(raw_lw[0]), float(raw_lw[1]))
            else:
                lw_arr = np.asarray(raw_lw, dtype=np.float64)
                if lw_arr.ndim == 0:
                    resolved_lw = float(lw_arr.item())
                elif lw_arr.shape == u_arr.shape:
                    resolved_lw_field = lw_arr
                else:
                    raise ValueError(
                        f"streamplot() linewidth array shape {lw_arr.shape} != U/V shape {u_arr.shape}"
                    )
        if vary_linewidth and resolved_lw_range is None and resolved_lw_field is None:
            base = resolved_lw if resolved_lw is not None else 1.1
            resolved_lw_range = (max(0.35, 0.45 * base), max(1.2, 2.2 * base))

        resolved_arrow = (
            float(arrowsize) if arrowsize is not None else float(arrow_size)
        )

        mappable: Mappable | None = None
        if raw_cmap is not None or cmap_kw or color_field is not None:
            field_vals = (
                color_field if color_field is not None else np.hypot(u_arr, v_arr)
            )
            mappable = self._resolve_2d_style(
                field_vals,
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
            resolved_cmap: str | None = (
                mappable.colormap if mappable is not None else None
            )
        else:
            resolved_cmap = None

        density_y: float | None = None
        if isinstance(density, (int, float, np.number)):
            density_x = float(density)
        else:
            d_arr = np.asarray(density, dtype=np.float64).ravel()
            if d_arr.size == 1:
                density_x = float(d_arr[0])
            elif d_arr.size == 2:
                density_x = float(d_arr[0])
                density_y = float(d_arr[1])
            else:
                raise ValueError(
                    f"streamplot() density must be a scalar or 2-element (dx, dy) sequence, got shape {d_arr.shape}"
                )

        self._handle.add_streamplot(
            self._id,
            x_arr,
            y_arr,
            u_arr,
            v_arr,
            density=density_x,
            color=resolved_color,
            colormap=resolved_cmap,
            linewidth=resolved_lw,
            arrow_size=resolved_arrow,
            alpha=float(alpha),
            label=label,
            zorder=_coerce_zorder(zorder),
            vmin=float(mappable.vmin) if mappable is not None else vmin,
            vmax=float(mappable.vmax) if mappable is not None else vmax,
            linewidth_range=resolved_lw_range,
            linewidth_field=resolved_lw_field,
            density_y=density_y,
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

    stream = streamplot
