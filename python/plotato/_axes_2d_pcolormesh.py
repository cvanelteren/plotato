"""Pseudocolor mesh rendering method (`pcolormesh`) for Plotato Axes."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING
import numpy as np
from ._axes_helpers import (
    Mappable,
    _centers_to_edges,
    _coerce_single_color,
    _coerce_zorder,
    _format_xarray_label,
    _is_duck_xarray_dataarray,
    _reproject_wcs_2d_grid,
    _slice_nd_plane,
    _wrap_globe_grid,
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


class _Axes2DPcolormeshMixin(_MixinBase):
    """Pseudocolor mesh rendering method (`pcolormesh`) for Plotato Axes."""

    def pcolormesh(
        self,
        *args: ArrayLike | str,
        x: DataKeyOrArray | None = None,
        y: DataKeyOrArray | None = None,
        z: DataKeyOrArray | None = None,
        data: DataContainer | None = None,
        transpose: bool = False,
        cmap: ColormapLike | None = None,
        colormap: ColormapLike | None = None,
        colors: ColorSequence | None = None,
        cmap_kw: dict[str, object] | None = None,
        sequential: bool = False,
        cyclic: bool = False,
        diverging: bool | None = None,
        qualitative: bool = False,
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
        extend: ExtendKind | str | None = None,
        globe: bool = False,
        slices: Sequence[str | int] | None = None,
        transform: TransformLike | None = None,
        inbounds: bool | None = None,
        autoformat: bool = True,
        alpha: float | None = 1.0,
        edgecolor: ColorLike | ColorSequence | None = None,
        edgecolors: ColorLike | ColorSequence | None = None,
        ec: ColorLike | ColorSequence | None = None,
        linewidth: float | None = None,
        linewidths: float | None = None,
        lw: float | None = None,
        label: str | None = None,
        labels: bool | None = None,
        labels_kw: Mapping[str, object] | None = None,
        zorder: float | None = None,
        colorbar: GuidePlacement | None = None,
        colorbar_kw: dict[str, object] | None = None,
        legend: GuidePlacement | None = None,
        legend_kw: dict[str, object] | None = None,
        **extra_kwargs: object,
    ) -> Mappable:
        r"""Plot a 2D pseudocolor quadrilateral mesh on rectilinear or curvilinear coordinates.

        Supports both 1D rectilinear edges/centers and 2D curvilinear coordinate
        arrays ``(lon2d, lat2d)`` such as rotated-pole CORDEX or tripolar ocean
        grids, with automatic dateline-jump culling and degenerate-cell
        filtering on geographic axes.

        Parameters
        ----------
        *args : Any
            Positional ``(Z,)`` or ``(X, Y, Z)`` coordinates and 2D scalar
            field. ``X`` and ``Y`` may be 1D vectors or 2D curvilinear arrays
            matching ``Z.shape`` (centers) or ``(nrows + 1, ncols + 1)``
            (corners).
        x : 1D or 2D array-like, str, or None, optional
            Horizontal coordinate grid or key name in ``data``.
        y : 1D or 2D array-like, str, or None, optional
            Vertical coordinate grid or key name in ``data``.
        z : 2D array-like, str, or None, optional
            2D scalar field array or variable name in ``data``.
        data : Dataset, DataFrame, or mapping of str to array-like, optional
            Container resolving string keys for ``x``, ``y``, and ``z``.
        transpose : bool, default False
            If ``True``, transpose ``Z`` before rendering.
        cmap : str, Colormap, or None, optional
            Colormap name or :class:`~plotato.colors.Colormap` instance.
        colormap : str, Colormap, or None, optional
            Long alias for ``cmap`` specifying the colormap.
        colors : sequence of str or None, optional
            Explicit color sequence defining discrete quad colors.
        cmap_kw : dict of str to Any or None, optional
            Keyword arguments forwarded to :class:`~plotato.colors.Colormap`.
        sequential : bool, default False
            Force sequential colormap selection.
        cyclic : bool, default False
            Force cyclic colormap selection.
        diverging : bool or None, optional
            Force or disable diverging colormap selection.
        qualitative : bool, default False
            Force qualitative colormap selection.
        vmin : float or None, optional
            Lower normalization bound for scalar values.
        vmax : float or None, optional
            Upper normalization bound for scalar values.
        vcenter : float or None, optional
            Diverging center value for two-slope color normalization.
        norm : Normalize, str, or None, optional
            Color normalizer instance or name (e.g. ``'log'``, ``LogNorm``).
        norm_kw : dict of str to Any or None, optional
            Keyword arguments forwarded when constructing a named ``norm``.
        levels : int, sequence of float, or None, optional
            Discrete level count or explicit monotonic bin edges.
        values : sequence of float or None, optional
            UltraPlot alias for discrete color level centers.
        discrete : bool or None, optional
            Whether to use discrete binned colormap lookup.
        robust : bool, float, or tuple of (float, float) or None, optional
            Compute color limits from robust percentiles instead of raw min/max.
        symmetric : bool, default False
            Center color limits symmetrically around zero or ``vcenter``.
        positive : bool, default False
            Constrain auto-computed color limits to non-negative values.
        negative : bool, default False
            Constrain auto-computed color limits to non-positive values.
        nozero : bool, default False
            Exclude zero from automatically generated discrete levels.
        extend : {'neither', 'min', 'max', 'both'} or None, optional
            Out-of-range colorbar extension arrows.
        globe : bool, default False
            Ensure cyclic longitudinal wrap-around on global geographic grids.
        slices : sequence of (str or int) or None, optional
            Optional slice selectors reducing ND arrays to 2D.
        transform : Transform or str or None, optional
            Source coordinate reference system or transform for ``(X, Y)``.
        inbounds : bool or None, optional
            Restrict color auto-scaling to cells inside explicit axes bounds.
        autoformat : bool, default True
            Automatically apply xarray/DataFrame labels and units.
        alpha : float or None, default 1.0
            Quad fill opacity in ``[0, 1]``.
        edgecolor : str or None, optional
            Optional grid cell outline color (overridden by ``edgecolors``/``ec``).
        edgecolors : str or None, optional
            Matplotlib plural alias for ``edgecolor`` specifying quad outlines.
        ec : str or None, optional
            Short alias for ``edgecolor`` specifying quad border color.
        linewidth : float or None, optional
            Cell outline stroke width in points.
        linewidths : float or None, optional
            Matplotlib plural alias for ``linewidth`` in points.
        lw : float or None, optional
            Short alias for ``linewidth`` in points.
        label : str or None, optional
            Optional series label.
        labels : bool, str, or None, optional
            Overlay formatted numeric values inside mesh cells.
        labels_kw : mapping of str to Any or None, optional
            Styling keyword arguments for cell labels.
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
            Additional quad mesh styling keyword arguments.

        Returns
        -------
        Mappable
            Color-mapped handle usable with ``ax.colorbar(m)`` or
            ``fig.colorbar(m)``.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> x = np.linspace(-2.5, 2.5, 45)
        >>> y = np.linspace(-2.0, 2.0, 38)
        >>> X, Y = np.meshgrid(x, y)
        >>> Z = np.sin(X) * np.cos(1.2 * Y)
        >>> fig, ax = plt.subplots(refwidth=4.2, refheight=3.2)
        >>> m = ax.pcolormesh(X, Y, Z, cmap="RdBu_r", symmetric=True, colorbar="r",
        ...                   colorbar_kw={"label": "Anomaly ($\\psi$)"})
        >>> ax.format(xlabel="Zonal ($x$, km)", ylabel="Meridional ($y$, km)")
        >>> fig.save("pcolormesh_anomaly.svg")
        """
        _mode_count = sum(bool(f) for f in (sequential, cyclic, diverging, qualitative))
        if _mode_count > 1:
            import warnings as _warnings

            _warnings.warn(
                "Conflicting colormap mode flags (sequential/diverging/cyclic/qualitative); using first active mode.",
                UserWarning,
                stacklevel=2,
            )
        if qualitative and discrete is False:
            import warnings as _warnings

            _warnings.warn(
                "Ignoring discrete=False with qualitative=True.",
                UserWarning,
                stacklevel=2,
            )
        eff_args = list(args)
        if not eff_args and z is not None:
            if x is not None and y is not None:
                eff_args = [x, y, z]
            else:
                eff_args = [z]
        if data is not None:
            eff_args = [data[a] if isinstance(a, str) else a for a in eff_args]

        auto_cbar_label_pm: str | None = None
        is_curvilinear = False
        if len(eff_args) == 1:
            z_src = eff_args[0]
            x_coord_arr = None
            y_coord_arr = None
            curv_x2d = None
            curv_y2d = None
            if _is_duck_xarray_dataarray(z_src):
                da = z_src
                dims = tuple(getattr(da, "dims", ()))
                coords = getattr(da, "coords", {})
                if autoformat:
                    auto_cbar_label_pm = _format_xarray_label(da)
                z_arr = np.asarray(getattr(da, "values", da), dtype=np.float64)
                if transpose:
                    z_arr = z_arr.T
                    dims = tuple(reversed(dims))
                if len(dims) >= 2:
                    if dims[1] in coords:
                        x_coord_arr = np.asarray(
                            getattr(coords[dims[1]], "values", coords[dims[1]]),
                            dtype=np.float64,
                        ).ravel()
                    if dims[0] in coords:
                        y_coord_arr = np.asarray(
                            getattr(coords[dims[0]], "values", coords[dims[0]]),
                            dtype=np.float64,
                        ).ravel()
                    # Detect 2D curvilinear auxiliary lon/lat coordinates (e.g. CORDEX/NEMO)
                    if self._is_geo_projection():
                        lon_key = next(
                            (
                                k
                                for k in (
                                    "lon",
                                    "longitude",
                                    "lon2d",
                                    "nav_lon",
                                    "TLONG",
                                )
                                if k in coords
                            ),
                            None,
                        )
                        lat_key = next(
                            (
                                k
                                for k in ("lat", "latitude", "lat2d", "nav_lat", "TLAT")
                                if k in coords
                            ),
                            None,
                        )
                        if lon_key is not None and lat_key is not None:
                            lx = np.asarray(
                                getattr(coords[lon_key], "values", coords[lon_key]),
                                dtype=np.float64,
                            )
                            ly = np.asarray(
                                getattr(coords[lat_key], "values", coords[lat_key]),
                                dtype=np.float64,
                            )
                            if transpose and lx.ndim == 2 and ly.ndim == 2:
                                lx = lx.T
                                ly = ly.T
                            nr_z, nc_z = z_arr.shape[:2]
                            if (
                                lx.ndim == 2
                                and ly.ndim == 2
                                and lx.shape == ly.shape
                                and lx.shape
                                in (
                                    (nr_z, nc_z),
                                    (nr_z + 1, nc_z + 1),
                                )
                            ):
                                curv_x2d = lx
                                curv_y2d = ly
                    if autoformat:
                        xl = (
                            _format_xarray_label(coords[dims[1]], fallback=str(dims[1]))
                            if dims[1] in coords
                            else str(dims[1])
                        )
                        yl = (
                            _format_xarray_label(coords[dims[0]], fallback=str(dims[0]))
                            if dims[0] in coords
                            else str(dims[0])
                        )
                        self._apply_autoformat_labels(xl, yl)
                        if curv_x2d is None:
                            self._maybe_auto_reverse(
                                x_arr=x_coord_arr, y_arr=y_coord_arr
                            )
                z_grid = z_arr
            else:
                z_grid = np.asarray(z_src, dtype=np.float64)
                if transpose:
                    z_grid = z_grid.T
            if slices is not None:
                z_grid = _slice_nd_plane(z_grid, slices)
            if curv_x2d is not None and curv_y2d is not None:
                is_curvilinear = True
                x_edges = curv_x2d
                y_edges = curv_y2d
            elif _is_wcs_transform(transform):
                px_1d, py_1d, z_grid = _reproject_wcs_2d_grid(
                    self, x_coord_arr, y_coord_arr, z_grid, transform
                )
                x_edges = _centers_to_edges(px_1d)
                y_edges = _centers_to_edges(py_1d)
            else:
                nrows, ncols = z_grid.shape
                if x_coord_arr is not None and x_coord_arr.size in (ncols, ncols + 1):
                    x_edges = (
                        _centers_to_edges(x_coord_arr)
                        if x_coord_arr.size == ncols
                        else x_coord_arr
                    )
                else:
                    x_edges = np.arange(ncols + 1, dtype=np.float64) - 0.5
                if y_coord_arr is not None and y_coord_arr.size in (nrows, nrows + 1):
                    y_edges = (
                        _centers_to_edges(y_coord_arr)
                        if y_coord_arr.size == nrows
                        else y_coord_arr
                    )
                else:
                    y_edges = np.arange(nrows + 1, dtype=np.float64) - 0.5
        elif len(eff_args) == 3:
            x_raw = np.asarray(
                getattr(eff_args[0], "values", eff_args[0])
                if _is_duck_xarray_dataarray(eff_args[0])
                else eff_args[0],
                dtype=np.float64,
            )
            y_raw = np.asarray(
                getattr(eff_args[1], "values", eff_args[1])
                if _is_duck_xarray_dataarray(eff_args[1])
                else eff_args[1],
                dtype=np.float64,
            )
            if autoformat and _is_duck_xarray_dataarray(eff_args[2]):
                auto_cbar_label_pm = _format_xarray_label(eff_args[2])
            z_grid = np.asarray(
                getattr(eff_args[2], "values", eff_args[2])
                if _is_duck_xarray_dataarray(eff_args[2])
                else eff_args[2],
                dtype=np.float64,
            )
            if transpose:
                if x_raw.ndim == 2 and y_raw.ndim == 2 and x_raw.shape == y_raw.shape:
                    x_raw = x_raw.T
                    y_raw = y_raw.T
                z_grid = z_grid.T
            if slices is not None:
                z_grid = _slice_nd_plane(z_grid, slices)
            nrows, ncols = z_grid.shape

            use_curvilinear_2d = False
            if x_raw.ndim == 2 and y_raw.ndim == 2 and not _is_wcs_transform(transform):
                valid_2d_shapes = x_raw.shape == y_raw.shape and x_raw.shape in (
                    (nrows, ncols),
                    (nrows + 1, ncols + 1),
                )
                if valid_2d_shapes:
                    is_sep = (
                        x_raw.shape[0] >= 1
                        and x_raw.shape[1] >= 1
                        and bool(
                            np.allclose(
                                x_raw,
                                x_raw[0:1, :],
                                rtol=0.0,
                                atol=1e-12,
                                equal_nan=True,
                            )
                        )
                        and bool(
                            np.allclose(
                                y_raw,
                                y_raw[:, 0:1],
                                rtol=0.0,
                                atol=1e-12,
                                equal_nan=True,
                            )
                        )
                    )
                    if not is_sep:
                        use_curvilinear_2d = True

            if use_curvilinear_2d:
                is_curvilinear = True
                x_edges = x_raw
                y_edges = y_raw
            else:
                x_1d = x_raw[0, :] if x_raw.ndim == 2 else x_raw
                y_1d = y_raw[:, 0] if y_raw.ndim == 2 else y_raw
                if _is_wcs_transform(transform):
                    px_1d, py_1d, z_grid = _reproject_wcs_2d_grid(
                        self, x_1d, y_1d, z_grid, transform
                    )
                    x_edges = _centers_to_edges(px_1d)
                    y_edges = _centers_to_edges(py_1d)
                else:
                    if autoformat:
                        self._maybe_auto_reverse(x_arr=x_1d, y_arr=y_1d)
                    if globe:
                        x_1d, y_1d, z_grid = _wrap_globe_grid(x_1d, y_1d, z_grid)
                        nrows, ncols = z_grid.shape
                    x_edges = _centers_to_edges(x_1d) if x_1d.size == ncols else x_1d
                    y_edges = _centers_to_edges(y_1d) if y_1d.size == nrows else y_1d
                    # Keep QuadMesh edges ascending for Rust while preserving data alignment
                    if x_edges.size >= 2 and float(x_edges[0]) > float(x_edges[-1]):
                        x_edges = x_edges[::-1].copy()
                        z_grid = z_grid[:, ::-1].copy()
                    if y_edges.size >= 2 and float(y_edges[0]) > float(y_edges[-1]):
                        y_edges = y_edges[::-1].copy()
                        z_grid = z_grid[::-1, :].copy()
                    if globe:
                        x_edges = np.clip(x_edges, -180.0, 180.0)
                        y_edges = np.clip(y_edges, -90.0, 90.0)
        else:
            raise TypeError("pcolormesh() expects (Z,) or (X, Y, Z)")

        # inbounds=True: compute auto vmin/vmax from cells inside current xlim/ylim
        z_for_style = z_grid
        eff_inbounds = bool(inbounds) if inbounds is not None else False
        if eff_inbounds and (self._user_xlim or self._user_ylim):
            if is_curvilinear:
                if x_edges.shape == z_grid.shape:
                    xc2, yc2 = x_edges, y_edges
                else:
                    xc2 = 0.25 * (
                        x_edges[:-1, :-1]
                        + x_edges[:-1, 1:]
                        + x_edges[1:, :-1]
                        + x_edges[1:, 1:]
                    )
                    yc2 = 0.25 * (
                        y_edges[:-1, :-1]
                        + y_edges[:-1, 1:]
                        + y_edges[1:, :-1]
                        + y_edges[1:, 1:]
                    )
                mask2 = np.ones(z_grid.shape, dtype=bool)
                if self._user_xlim:
                    xlo, xhi = self.get_xlim()
                    mask2 &= (xc2 >= min(xlo, xhi)) & (xc2 <= max(xlo, xhi))
                if self._user_ylim:
                    ylo, yhi = self.get_ylim()
                    mask2 &= (yc2 >= min(ylo, yhi)) & (yc2 <= max(ylo, yhi))
                if np.any(mask2):
                    z_for_style = z_grid[mask2]
            else:
                xc = 0.5 * (x_edges[:-1] + x_edges[1:])
                yc = 0.5 * (y_edges[:-1] + y_edges[1:])
                xmask = np.ones(xc.size, dtype=bool)
                ymask = np.ones(yc.size, dtype=bool)
                if self._user_xlim:
                    xlo, xhi = self.get_xlim()
                    xmask = (xc >= min(xlo, xhi)) & (xc <= max(xlo, xhi))
                if self._user_ylim:
                    ylo, yhi = self.get_ylim()
                    ymask = (yc >= min(ylo, yhi)) & (yc <= max(ylo, yhi))
                if np.any(xmask) and np.any(ymask):
                    z_for_style = z_grid[np.ix_(ymask, xmask)]

        mappable = self._resolve_2d_style(
            z_for_style,
            cmap=cmap,
            colormap=colormap,
            colors=colors,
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
            default_discrete=(norm is None),
        )
        if auto_cbar_label_pm is not None:
            mappable.cbar_label = auto_cbar_label_pm
        x_edges = np.ascontiguousarray(x_edges, dtype=np.float64)
        y_edges = np.ascontiguousarray(y_edges, dtype=np.float64)
        z_grid = np.ascontiguousarray(z_grid, dtype=np.float64)
        raw_ec = (
            edgecolor
            if edgecolor is not None
            else (edgecolors if edgecolors is not None else ec)
        )
        resolved_ec: str | None = None
        if raw_ec is not None:
            if isinstance(raw_ec, str):
                s_ec = raw_ec.strip()
                if s_ec and s_ec.lower() not in ("none", "transparent", "face"):
                    resolved_ec = _coerce_single_color(s_ec) or s_ec
            else:
                resolved_ec = _coerce_single_color(raw_ec)
                if resolved_ec is not None and resolved_ec.strip().lower() in (
                    "none",
                    "transparent",
                ):
                    resolved_ec = None
        raw_lw = (
            linewidth
            if linewidth is not None
            else (linewidths if linewidths is not None else lw)
        )
        resolved_lw: float | None = None
        if raw_lw is not None:
            if isinstance(raw_lw, (list, tuple, np.ndarray)):
                arr_lw = np.asarray(raw_lw, dtype=np.float64).ravel()
                if arr_lw.size > 0 and np.isfinite(arr_lw[0]):
                    resolved_lw = float(arr_lw[0])
            else:
                resolved_lw = float(raw_lw)
        self._handle.add_quadmesh(
            self._id,
            x_edges,
            y_edges,
            z_grid,
            colormap=mappable.colormap,
            vmin=mappable.vmin,
            vmax=mappable.vmax,
            alpha=1.0 if alpha is None else float(alpha),
            edgecolor=resolved_ec,
            linewidth=resolved_lw,
            label=label,
            zorder=_coerce_zorder(zorder),
        )
        self.collections.append(mappable)
        if labels and not is_curvilinear:
            x_centers = 0.5 * (x_edges[:-1] + x_edges[1:])
            y_centers = 0.5 * (y_edges[:-1] + y_edges[1:])
            self._annotate_2d_cells(
                z_grid,
                x_centers,
                y_centers,
                mappable,
                alpha=1.0 if alpha is None else float(alpha),
                labels=labels,
                labels_kw=labels_kw,
            )
        self._maybe_add_guides(
            mappable,
            colorbar=colorbar,
            colorbar_kw=colorbar_kw,
            legend=legend,
            legend_kw=legend_kw,
        )
        return mappable

    pcolor = pcolormesh

    pcolorfast = pcolormesh
