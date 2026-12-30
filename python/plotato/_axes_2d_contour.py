"""Contour line implementation and `contour` method for Plotato Axes."""

from __future__ import annotations

from collections.abc import Sequence
import math
import numbers
from typing import TYPE_CHECKING, Any
import numpy as np
from ._axes_helpers import (
    Mappable,
    _coerce_zorder,
    _format_xarray_label,
    _is_duck_xarray_dataarray,
    _reproject_wcs_2d_grid,
    _slice_nd_plane,
)
from ._typing import (
    ArrayLike,
    ColorLike,
    ColormapLike,
    ColorSequence,
    DataContainer,
    DataKeyOrArray,
    ExtendKind,
    GuidePlacement,
    LevelsLike,
    LineStyleLike,
    NormLike,
    TransformLike,
)
from .wcs import _is_wcs_transform

if TYPE_CHECKING:
    pass


if TYPE_CHECKING:
    from ._typing_protocols import _AxesMixinHost as _MixinBase
else:
    _MixinBase = object


def _coerce_contour_linewidths(
    raw_lw: object,
) -> tuple[float, list[float] | None]:
    """Validate scalar or per-level sequence contour linewidths.

    Returns ``(default_linewidth, per_level_linewidths)`` where
    ``per_level_linewidths`` is ``None`` for scalar inputs.
    """
    if isinstance(raw_lw, bool):
        raise TypeError(
            "linewidths must be a finite positive real number or sequence, not bool"
        )
    if isinstance(raw_lw, (str, bytes)):
        raise TypeError(
            "linewidths must be a finite positive real number or sequence, not str/bytes"
        )
    if isinstance(raw_lw, (complex, np.complexfloating)):
        raise TypeError(
            "linewidths must be a finite positive real number or sequence, not complex"
        )
    if isinstance(raw_lw, np.ndarray) and raw_lw.ndim == 0:
        raw_lw = raw_lw.item()
        if isinstance(raw_lw, (bool, complex, np.complexfloating)):
            raise TypeError(
                "linewidths must be a finite positive real number or sequence"
            )
    if isinstance(raw_lw, (numbers.Real, np.integer, np.floating)):
        w = float(raw_lw)
        if not math.isfinite(w) or w <= 0.0:
            raise ValueError(f"linewidths must be finite and positive, got {raw_lw!r}")
        return w, None
    if isinstance(raw_lw, np.ndarray):
        if raw_lw.ndim > 1:
            raise ValueError(
                f"linewidths sequence must be 1D, got {raw_lw.ndim}D array"
            )
        items: Sequence[object] = raw_lw.tolist()
    elif isinstance(raw_lw, Sequence):
        items = raw_lw
    else:
        raise TypeError(
            f"linewidths must be a finite positive real number or sequence, got {type(raw_lw).__name__}"
        )
    if len(items) == 0:
        raise ValueError("linewidths sequence must not be empty")
    parsed: list[float] = []
    for item in items:
        if isinstance(item, (bool, complex, np.complexfloating)) or not isinstance(
            item, (numbers.Real, np.integer, np.floating)
        ):
            raise TypeError(
                f"linewidths entries must be real numbers, got {type(item).__name__}"
            )
        w = float(item)
        if not math.isfinite(w) or w <= 0.0:
            raise ValueError(
                f"linewidths entries must be finite and positive, got {item!r}"
            )
        parsed.append(w)
    return parsed[0], parsed


class _Axes2DContourMixin(_MixinBase):
    """Contour line implementation and `contour` method for Plotato Axes."""

    def _contour_impl(
        self,
        args: tuple[Any, ...],
        filled: bool,
        levels: LevelsLike | None,
        cmap: ColormapLike | None,
        colormap: ColormapLike | None,
        cmap_kw: dict[str, Any] | None,
        sequential: bool = False,
        cyclic: bool = False,
        diverging: bool | None = None,
        qualitative: bool = False,
        vmin: float | None = None,
        vmax: float | None = None,
        vcenter: float | None = None,
        norm: NormLike | None = None,
        norm_kw: dict[str, Any] | None = None,
        values: LevelsLike | None = None,
        discrete: bool | None = None,
        robust: bool | float | tuple[float, float] | None = None,
        symmetric: bool = False,
        positive: bool = False,
        negative: bool = False,
        nozero: bool = False,
        extend: str | None = None,
        linewidth: float = 1.0,
        linewidths: list[float] | None = None,
        alpha: float = 1.0,
        label: str | None = None,
        zorder: float | None = None,
        colorbar: GuidePlacement | None = None,
        colorbar_kw: dict[str, object] | None = None,
        legend: GuidePlacement | None = None,
        legend_kw: dict[str, object] | None = None,
        slices: Sequence[str | int] | None = None,
        transform: TransformLike | None = None,
        cbar_label: str | None = None,
        autoformat: bool = True,
        linestyles: list[str] | None = None,
    ) -> Mappable:
        if len(args) == 1:
            z = np.asarray(args[0], dtype=np.float64)
            if slices is not None:
                z = _slice_nd_plane(z, slices)
            if _is_wcs_transform(transform):
                x, y, z = _reproject_wcs_2d_grid(self, None, None, z, transform)
            else:
                nrows, ncols = z.shape
                x = np.arange(ncols, dtype=np.float64)
                y = np.arange(nrows, dtype=np.float64)
        elif len(args) == 2:
            z = np.asarray(args[0], dtype=np.float64)
            if slices is not None:
                z = _slice_nd_plane(z, slices)
            if _is_wcs_transform(transform):
                x, y, z = _reproject_wcs_2d_grid(self, None, None, z, transform)
            else:
                nrows, ncols = z.shape
                x = np.arange(ncols, dtype=np.float64)
                y = np.arange(nrows, dtype=np.float64)
            if levels is None:
                levels = args[1]
        elif len(args) == 3:
            x = np.asarray(args[0], dtype=np.float64)
            y = np.asarray(args[1], dtype=np.float64)
            z = np.asarray(args[2], dtype=np.float64)
            if slices is not None:
                z = _slice_nd_plane(z, slices)
            if _is_wcs_transform(transform):
                x_1d = x[0, :] if x.ndim == 2 else x
                y_1d = y[:, 0] if y.ndim == 2 else y
                x, y, z = _reproject_wcs_2d_grid(self, x_1d, y_1d, z, transform)
        elif len(args) == 4:
            x = np.asarray(args[0], dtype=np.float64)
            y = np.asarray(args[1], dtype=np.float64)
            z = np.asarray(args[2], dtype=np.float64)
            if slices is not None:
                z = _slice_nd_plane(z, slices)
            if _is_wcs_transform(transform):
                x_1d = x[0, :] if x.ndim == 2 else x
                y_1d = y[:, 0] if y.ndim == 2 else y
                x, y, z = _reproject_wcs_2d_grid(self, x_1d, y_1d, z, transform)
            if levels is None:
                levels = args[3]
        else:
            raise TypeError(
                "contour/contourf() expects (Z,), (X, Y, Z), or (X, Y, Z, levels)"
            )

        # Convert cell-edge coordinates (ncols+1 / nrows+1) to cell centers for contour/contourf
        if z.ndim == 2:
            nrows, ncols = z.shape
            if x.ndim == 1 and x.size == ncols + 1:
                x = 0.5 * (x[:-1] + x[1:])
            elif x.ndim == 2 and x.shape == (nrows + 1, ncols + 1):
                x = 0.25 * (x[:-1, :-1] + x[:-1, 1:] + x[1:, :-1] + x[1:, 1:])
            if y.ndim == 1 and y.size == nrows + 1:
                y = 0.5 * (y[:-1] + y[1:])
            elif y.ndim == 2 and y.shape == (nrows + 1, ncols + 1):
                y = 0.25 * (y[:-1, :-1] + y[:-1, 1:] + y[1:, :-1] + y[1:, 1:])
            if autoformat and not _is_wcs_transform(transform):
                x_1d_c = x[0, :] if x.ndim == 2 else x
                y_1d_c = y[:, 0] if y.ndim == 2 else y
                self._maybe_auto_reverse(x_arr=x_1d_c, y_arr=y_1d_c)

        mappable = self._resolve_2d_style(
            z,
            cmap=cmap,
            colormap=colormap,
            cmap_kw=cmap_kw,
            sequential=sequential,
            cyclic=cyclic,
            diverging=diverging,
            qualitative=qualitative,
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
            default_discrete=filled,
            preserve_existing_boundary_norm=(
                not filled and discrete is not True and norm is None
            ),
        )
        if cbar_label is not None:
            mappable.cbar_label = cbar_label
        eff_levels = mappable.levels if mappable.levels is not None else levels
        x = np.ascontiguousarray(x, dtype=np.float64)
        y = np.ascontiguousarray(y, dtype=np.float64)
        z = np.ascontiguousarray(z, dtype=np.float64)
        self._last_contour_data = (x, y, z, eff_levels)
        self._handle.add_contour(
            self._id,
            x,
            y,
            z,
            levels=eff_levels,
            filled=filled,
            colormap=mappable.colormap,
            vmin=mappable.vmin,
            vmax=mappable.vmax,
            linewidth=float(linewidth),
            alpha=1.0 if alpha is None else float(alpha),
            label=label,
            zorder=_coerce_zorder(zorder),
            extend=mappable.extend,
            linestyles=linestyles,
        )
        if linewidths is not None:
            self._handle.set_last_contour_linewidths(self._id, linewidths)
        self.collections.append(mappable)
        self._maybe_add_guides(
            mappable,
            colorbar=colorbar,
            colorbar_kw=colorbar_kw,
            legend=legend,
            legend_kw=legend_kw,
        )
        return mappable

    def _resolve_monochrome_contour_cmap(
        self,
        color: ColorLike | None,
        colors: ColorLike | ColorSequence | None,
        linestyles: LineStyleLike | Sequence[LineStyleLike] | None,
    ) -> str | None:
        raw = color if color is not None else colors
        if raw is None:
            return None
        if isinstance(raw, (list, tuple)):
            if len(raw) == 0:
                return None
            raw = raw[0]
        from .colors import parse_color_rgba, rgba_to_hex

        rgba = parse_color_rgba(str(raw))
        hex_col = rgba_to_hex(rgba, include_alpha=False)
        ls_tok = str(linestyles).strip().lower() if linestyles is not None else ""
        neg_dash = ls_tok not in ("solid", "-", "none")
        prefix = "__mono_dash_" if neg_dash else "__mono_solid_"
        name = f"{prefix}{hex_col.lstrip('#')}"
        lut = np.empty((2, 4), dtype=np.uint8)
        lut[:, 0] = int(round(rgba[0] * 255))
        lut[:, 1] = int(round(rgba[1] * 255))
        lut[:, 2] = int(round(rgba[2] * 255))
        lut[:, 3] = int(round(rgba[3] * 255))
        self._handle.register_colormap(name, lut.tolist())
        return name

    def contour(
        self,
        *args: ArrayLike | LevelsLike | str,
        z: DataKeyOrArray | None = None,
        data: DataContainer | None = None,
        levels: LevelsLike | None = None,
        values: LevelsLike | None = None,
        discrete: bool | None = None,
        cmap: ColormapLike | None = None,
        colormap: ColormapLike | None = None,
        cmap_kw: dict[str, object] | None = None,
        color: ColorLike | None = None,
        colors: ColorLike | ColorSequence | None = None,
        sequential: bool = False,
        cyclic: bool = False,
        diverging: bool | None = None,
        qualitative: bool = False,
        linestyles: LineStyleLike | Sequence[LineStyleLike] | None = None,
        vmin: float | None = None,
        vmax: float | None = None,
        vcenter: float | None = None,
        norm: NormLike | None = None,
        norm_kw: dict[str, object] | None = None,
        robust: bool | float | tuple[float, float] | None = None,
        symmetric: bool = False,
        positive: bool = False,
        negative: bool = False,
        nozero: bool = False,
        extend: ExtendKind | str | None = None,
        linewidths: float | Sequence[float] | np.ndarray = 1.3,
        linewidth: float | Sequence[float] | np.ndarray | None = None,
        lw: float | Sequence[float] | np.ndarray | None = None,
        labels: bool = False,
        labels_kw: dict[str, object] | None = None,
        inbounds: bool | None = None,
        autoformat: bool = True,
        slices: Sequence[str | int] | None = None,
        transform: TransformLike | None = None,
        alpha: float = 1.0,
        label: str | None = None,
        zorder: float | None = None,
        colorbar: GuidePlacement | None = None,
        colorbar_kw: dict[str, object] | None = None,
        legend: GuidePlacement | None = None,
        legend_kw: dict[str, object] | None = None,
        **extra_kwargs: object,
    ) -> Mappable:
        r"""Draw isoline contour lines for a 2D scalar field ``Z(X, Y)``.

        Computes marching-squares isolines at automatically chosen or explicit
        ``levels``, supporting single-color or colormapped lines, negative-dash
        styles, inline ``labels=True`` annotations, and colorbar attachment.

        Parameters
        ----------
        *args : Any
            Positional ``(Z,)`` or ``(X, Y, Z)`` grid coordinates and 2D scalar
            values (1D or 2D ``X``/``Y`` matching ``Z.shape``).
        z : 2D array-like, str, or None, optional
            2D scalar field array or variable name when ``data`` is passed.
        data : Dataset, DataFrame, or mapping of str to array-like, optional
            Container resolving string keys for ``z`` and coordinates.
        levels : int, sequence of float, or None, optional
            Number of automatically selected contour levels or explicit
            monotonically increasing threshold sequence.
        values : sequence of float or None, optional
            UltraPlot alias for explicit contour threshold levels.
        discrete : bool or None, optional
            Whether to bind discrete color bands to the returned mappable.
        cmap : str, Colormap, or None, optional
            Colormap mapping contour level values to stroke colors.
        colormap : str, Colormap, or None, optional
            Long alias for ``cmap`` specifying the colormap.
        cmap_kw : dict of str to Any or None, optional
            Keyword arguments forwarded to :class:`~plotato.colors.Colormap`.
        color : str or None, optional
            Uniform stroke color for all isolines (overrides ``cmap``).
        colors : str, sequence of str, or None, optional
            Single color or cycling per-level stroke colors.
        sequential : bool, default False
            Force sequential colormap auto-selection.
        cyclic : bool, default False
            Force cyclic colormap auto-selection.
        diverging : bool or None, optional
            Force or disable diverging colormap auto-selection.
        qualitative : bool, default False
            Force qualitative colormap auto-selection.
        linestyles : str, sequence of str, or None, optional
            Line dash style (e.g. ``'solid'``, ``'dashed'``) or per-level
            sequence of dash patterns.
        vmin : float or None, optional
            Lower normalization bound for contour coloring.
        vmax : float or None, optional
            Upper normalization bound for contour coloring.
        vcenter : float or None, optional
            Diverging center value for two-slope color normalization.
        norm : Normalize, str, or None, optional
            Color normalizer instance or name (e.g. ``'log'``, ``LogNorm``).
        norm_kw : dict of str to Any or None, optional
            Keyword arguments forwarded when building a named ``norm``.
        robust : bool, float, or tuple of (float, float) or None, optional
            Compute auto-level bounds from robust percentiles.
        symmetric : bool, default False
            Center auto-computed contour levels symmetrically around zero.
        positive : bool, default False
            Constrain auto-computed levels to positive values.
        negative : bool, default False
            Constrain auto-computed levels to negative values.
        nozero : bool, default False
            Omit the zero contour level when auto-generating levels.
        extend : {'neither', 'min', 'max', 'both'} or None, optional
            Colorbar extension arrow specification.
        linewidths : float or sequence of float, default 1.3
            Contour line stroke width in points, or a per-level sequence
            cycled across contour levels.
        linewidth : float, sequence of float, or None, optional
            Singular alias overriding ``linewidths`` in points.
        lw : float, sequence of float, or None, optional
            Short alias overriding ``linewidths`` in points.
        labels : bool, default False
            If ``True``, automatically draw inline numeric contour labels via
            :meth:`clabel`.
        labels_kw : dict of str to Any or None, optional
            Extra keyword arguments forwarded to :meth:`clabel` when
            ``labels=True`` (e.g. ``fmt``, ``fontsize``, ``color``).
        inbounds : bool or None, optional
            Restrict level auto-ranging to grid points inside explicit axes
            bounds.
        autoformat : bool, default True
            Automatically apply xarray/DataFrame axis labels and units.
        slices : sequence of (str or int) or None, optional
            Optional slice selectors reducing ND arrays to 2D.
        transform : Transform or str or None, optional
            Source coordinate transform or geographic CRS.
        alpha : float, default 1.0
            Isoline stroke opacity in ``[0, 1]``.
        label : str or None, optional
            Optional legend label for the contour set.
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
        **extra_kwargs : Any
            Additional contour styling keyword arguments.

        Returns
        -------
        Mappable
            Color-mapped contour handle usable with ``clabel(...)`` and
            ``colorbar(...)``.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> x = np.linspace(-3.0, 3.0, 56)
        >>> y = np.linspace(-3.0, 3.0, 56)
        >>> X, Y = np.meshgrid(x, y)
        >>> Z = np.exp(-0.35 * ((X - 0.8) ** 2 + Y ** 2)) - 0.7 * np.exp(-0.5 * ((X + 1.0) ** 2 + (Y - 0.6) ** 2))
        >>> fig, ax = plt.subplots(refwidth=4.0, refheight=3.4)
        >>> ax.contour(X, Y, Z, levels=9, cmap="coolwarm", linewidths=1.4, labels=True)
        >>> ax.format(xlabel="Coordinate ($x$, m)", ylabel="Coordinate ($y$, m)")
        >>> fig.save("contour_dipole.svg")
        """
        eff_args = list(args)
        if not eff_args and z is not None:
            eff_args = [z]
        if data is not None:
            eff_args = [data[a] if isinstance(a, str) else a for a in eff_args]
        auto_xlabel: str | None = None
        auto_ylabel: str | None = None
        auto_cbar_label_c: str | None = None
        if len(eff_args) in (1, 2) and _is_duck_xarray_dataarray(eff_args[0]):
            da0 = eff_args[0]
            dims0 = tuple(getattr(da0, "dims", ()))
            coords0 = getattr(da0, "coords", {})
            if autoformat:
                auto_cbar_label_c = _format_xarray_label(da0)
            if len(dims0) == 2:
                dim_y, dim_x = dims0[0], dims0[1]
                if autoformat:
                    auto_xlabel = (
                        _format_xarray_label(coords0[dim_x], fallback=str(dim_x))
                        if dim_x in coords0
                        else str(dim_x)
                    )
                    auto_ylabel = (
                        _format_xarray_label(coords0[dim_y], fallback=str(dim_y))
                        if dim_y in coords0
                        else str(dim_y)
                    )
                if dim_x in coords0 and dim_y in coords0:
                    cx = np.asarray(getattr(coords0[dim_x], "values", coords0[dim_x]))
                    cy = np.asarray(getattr(coords0[dim_y], "values", coords0[dim_y]))
                    if (
                        cx.ndim == 1
                        and cy.ndim == 1
                        and cx.dtype.kind in "iuf"
                        and cy.dtype.kind in "iuf"
                    ):
                        if len(eff_args) == 1:
                            eff_args = [cx, cy, getattr(da0, "values")]
                        else:
                            eff_args = [cx, cy, getattr(da0, "values"), eff_args[1]]
        elif len(eff_args) >= 3 and autoformat:
            if _is_duck_xarray_dataarray(eff_args[0]):
                auto_xlabel = _format_xarray_label(eff_args[0])
            if _is_duck_xarray_dataarray(eff_args[1]):
                auto_ylabel = _format_xarray_label(eff_args[1])
            if _is_duck_xarray_dataarray(eff_args[2]):
                auto_cbar_label_c = _format_xarray_label(eff_args[2])
        eff_args = [
            getattr(a, "values") if _is_duck_xarray_dataarray(a) else a
            for a in eff_args
        ]
        if autoformat and (auto_xlabel is not None or auto_ylabel is not None):
            self._apply_autoformat_labels(auto_xlabel, auto_ylabel)

        raw_lw = (
            linewidth
            if linewidth is not None
            else (lw if lw is not None else linewidths)
        )
        eff_lw, eff_linewidths = _coerce_contour_linewidths(raw_lw)
        eff_cmap = cmap if cmap is not None else colormap
        if eff_cmap is None and (color is not None or colors is not None):
            eff_cmap = self._resolve_monochrome_contour_cmap(color, colors, linestyles)
        if eff_cmap is None:
            if cyclic:
                eff_cmap = "twilight"
            elif diverging:
                eff_cmap = "RdBu"
            elif qualitative:
                eff_cmap = "tab10"
        # Emit UltraPlot-compatible UserWarning when explicit sequence levels override level-gen kwargs
        _is_explicit_seq_levels = levels is not None and not isinstance(
            levels, (int, float, np.number, bool)
        )
        if _is_explicit_seq_levels:
            _ignored = []
            if symmetric:
                _ignored.append("symmetric")
            if positive:
                _ignored.append("positive")
            if negative:
                _ignored.append("negative")
            if nozero:
                _ignored.append("nozero")
            if extra_kwargs.get("locator") is not None:
                _ignored.append("locator")
            if extra_kwargs.get("locator_kw") is not None:
                _ignored.append("locator_kw")
            if _ignored:
                import warnings as _warnings

                _warnings.warn(
                    f"Ignoring {', '.join(_ignored)} because explicit 'levels' were provided.",
                    UserWarning,
                    stacklevel=2,
                )
        eff_linestyles: list[str] | None = None
        if linestyles is not None:
            if isinstance(linestyles, str):
                eff_linestyles = [linestyles]
            elif isinstance(linestyles, Sequence):
                eff_linestyles = [str(item) for item in linestyles]
            else:
                eff_linestyles = [str(linestyles)]
        mappable = self._contour_impl(
            args=tuple(eff_args),
            filled=False,
            levels=levels,
            cmap=eff_cmap,
            colormap=None,
            cmap_kw=cmap_kw,
            sequential=sequential,
            cyclic=cyclic,
            diverging=diverging,
            qualitative=qualitative,
            vmin=vmin,
            vmax=vmax,
            vcenter=vcenter,
            norm=norm,
            norm_kw=norm_kw,
            values=values,
            discrete=discrete,
            robust=robust,
            symmetric=symmetric,
            positive=positive,
            negative=negative,
            nozero=nozero,
            extend=extend,
            linewidth=eff_lw,
            linewidths=eff_linewidths,
            alpha=alpha,
            label=label,
            zorder=zorder,
            colorbar=colorbar,
            colorbar_kw=colorbar_kw,
            legend=legend,
            legend_kw=legend_kw,
            slices=slices,
            transform=transform,
            cbar_label=auto_cbar_label_c,
            autoformat=autoformat,
            linestyles=eff_linestyles,
        )
        if labels:
            self.clabel(mappable, **(dict(labels_kw) if labels_kw is not None else {}))
        return mappable
