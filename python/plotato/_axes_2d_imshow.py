"""Image rendering method (`imshow`) for Plotato Axes."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING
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


class _Axes2DImshowMixin(_MixinBase):
    """Image rendering method (`imshow`) for Plotato Axes."""

    def imshow(
        self,
        X: DataKeyOrArray | None = None,
        *,
        z: DataKeyOrArray | None = None,
        data: DataContainer | None = None,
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
        extent: Sequence[float] | None = None,
        origin: str = "upper",
        origin_lower: bool | None = None,
        interpolation: str = "nearest",
        slices: Sequence[str | int] | None = None,
        transform: TransformLike | None = None,
        inbounds: bool | None = None,
        autoformat: bool = True,
        alpha: float = 1.0,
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
        r"""Display a 2D raster image (or sliced ND array) with colormap normalization.

        Renders scalar ``(M, N)`` matrices via colormap normalization or direct
        RGB/RGBA ``(M, N, 3|4)`` images, with support for UltraPlot smart
        diverging/symmetric/robust limits, xarray coordinate autoformatting,
        cell-value labels, and attached colorbars.

        Parameters
        ----------
        X : 2D/3D array-like, DataArray, or None, optional
            Scalar image array of shape ``(M, N)``, RGB/RGBA image of shape
            ``(M, N, 3)`` or ``(M, N, 4)``, or xarray DataArray (or column/var
            name when ``data`` is passed).
        z : 2D array-like, str, or None, optional
            Alias for ``X`` supplying the 2D scalar field or variable name in
            ``data``.
        data : Dataset, DataFrame, or mapping of str to array-like, optional
            Container resolving string keys for ``X``/``z``.
        cmap : str, Colormap, or None, optional
            Colormap name or :class:`~plotato.colors.Colormap` instance for
            scalar fields.
        colormap : str, Colormap, or None, optional
            Long alias for ``cmap`` specifying the colormap.
        colors : sequence of str or None, optional
            Explicit list of colors constructing a discrete colormap.
        cmap_kw : dict of str to Any or None, optional
            Keyword arguments forwarded to :class:`~plotato.colors.Colormap`.
        sequential : bool, default False
            Force sequential colormap auto-selection.
        cyclic : bool, default False
            Force cyclic colormap auto-selection.
        diverging : bool or None, optional
            Force diverging colormap selection (auto-enabled when data spans
            zero unless overridden).
        qualitative : bool, default False
            Force qualitative/categorical colormap auto-selection.
        vmin : float or None, optional
            Lower data bound for scalar color normalization.
        vmax : float or None, optional
            Upper data bound for scalar color normalization.
        vcenter : float or None, optional
            Diverging midpoint value for two-slope normalization.
        norm : Normalize, str, or None, optional
            Color normalizer instance or name (e.g. ``'log'``, ``LogNorm``,
            ``TwoSlopeNorm``).
        norm_kw : dict of str to Any or None, optional
            Keyword arguments forwarded when constructing a named ``norm``.
        levels : int, sequence of float, or None, optional
            Discrete level count or explicit monotonic level boundaries.
        values : sequence of float or None, optional
            UltraPlot alias for discrete color level centers.
        discrete : bool or None, optional
            Whether to quantize colors into discrete bands.
        robust : bool, float, or tuple of (float, float) or None, optional
            Derive color limits from robust percentiles (2nd-98th when ``True``)
            to resist outliers.
        symmetric : bool, default False
            Center color limits symmetrically around zero or ``vcenter``.
        positive : bool, default False
            Constrain auto-computed color limits to non-negative values.
        negative : bool, default False
            Constrain auto-computed color limits to non-positive values.
        nozero : bool, default False
            Exclude ``0`` from auto-generated discrete levels.
        extend : {'neither', 'min', 'max', 'both'} or None, optional
            Out-of-range colorbar extension arrows.
        extent : sequence of 4 float or None, optional
            Bounding box ``(xmin, xmax, ymin, ymax)`` in data coordinates.
        origin : {'upper', 'lower'}, default 'upper'
            Place row index ``0`` at the top (``'upper'``) or bottom
            (``'lower'``) edge of the image.
        origin_lower : bool or None, optional
            Boolean shortcut overriding ``origin`` (``True`` sets ``'lower'``).
        interpolation : {'nearest', 'bilinear'}, default 'nearest'
            Resampling filter applied when scaling raster pixels.
        slices : sequence of (str or int) or None, optional
            Optional slice selectors reducing higher-dimensional arrays to 2D.
        transform : Transform or str or None, optional
            Coordinate transform (e.g. geo CRS) applied to image bounds.
        inbounds : bool or None, optional
            Restrict color auto-scaling to pixels inside explicit axes limits.
        autoformat : bool, default True
            Automatically apply xarray/DataFrame axis labels and tick metadata.
        alpha : float, default 1.0
            Image opacity in ``[0, 1]``.
        label : str or None, optional
            Optional series label.
        labels : bool, str, or None, optional
            Draw numeric cell value text overlays (``True`` or format string).
        labels_kw : mapping of str to Any or None, optional
            Extra styling arguments for cell text labels (e.g. ``fontsize``).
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
            Additional image rendering keyword arguments.

        Returns
        -------
        Mappable
            Color-mapped handle usable with ``ax.colorbar(m)`` or
            ``fig.colorbar(m)``.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> x = np.linspace(-3.0, 3.0, 64)
        >>> y = np.linspace(-3.0, 3.0, 64)
        >>> X, Y = np.meshgrid(x, y)
        >>> img = np.exp(-0.4 * (X ** 2 + Y ** 2)) * np.cos(2.0 * X)
        >>> fig, ax = plt.subplots(refwidth=3.8, refheight=3.4)
        >>> m = ax.imshow(img, cmap="magma", origin="lower", extent=(-3.0, 3.0, -3.0, 3.0), colorbar="r",
        ...               colorbar_kw={"label": "Intensity ($I$)"})
        >>> ax.format(xlabel="Position ($x$, mm)", ylabel="Position ($y$, mm)")
        >>> fig.save("imshow_interference.svg")
        """
        src_obj = X if X is not None else z
        if data is not None and isinstance(src_obj, str):
            src_obj = data[src_obj]
        auto_cbar_label: str | None = None
        x_coord_im: np.ndarray | None = None
        y_coord_im: np.ndarray | None = None
        autoformat_im = bool(extra_kwargs.pop("autoformat", True))
        if _is_duck_xarray_dataarray(src_obj):
            da_im = src_obj
            dims_im = tuple(getattr(da_im, "dims", ()))
            coords_im = getattr(da_im, "coords", {})
            if autoformat_im:
                auto_cbar_label = _format_xarray_label(da_im)
            if len(dims_im) >= 2:
                dim_y_im, dim_x_im = dims_im[0], dims_im[1]
                if autoformat_im:
                    xl_im = (
                        _format_xarray_label(
                            coords_im[dim_x_im], fallback=str(dim_x_im)
                        )
                        if dim_x_im in coords_im
                        else str(dim_x_im)
                    )
                    yl_im = (
                        _format_xarray_label(
                            coords_im[dim_y_im], fallback=str(dim_y_im)
                        )
                        if dim_y_im in coords_im
                        else str(dim_y_im)
                    )
                    self._apply_autoformat_labels(xl_im, yl_im)
                if dim_x_im in coords_im:
                    cx_raw = np.asarray(
                        getattr(coords_im[dim_x_im], "values", coords_im[dim_x_im])
                    ).ravel()
                    if cx_raw.dtype.kind in "iuf" and cx_raw.size >= 2:
                        x_coord_im = cx_raw.astype(np.float64)
                if dim_y_im in coords_im:
                    cy_raw = np.asarray(
                        getattr(coords_im[dim_y_im], "values", coords_im[dim_y_im])
                    ).ravel()
                    if cy_raw.dtype.kind in "iuf" and cy_raw.size >= 2:
                        y_coord_im = cy_raw.astype(np.float64)
            src_obj = getattr(da_im, "values")
        raw_arr = np.asarray(src_obj)
        if slices is not None:
            if raw_arr.ndim >= 4 and raw_arr.shape[-1] in (3, 4):
                # Slice leading dimensions while preserving trailing (H, W, 3|4) RGB/RGBA plane.
                n_lead = raw_arr.ndim - 3
                if len(slices) == n_lead and all(
                    isinstance(i, (int, np.integer)) for i in slices
                ):
                    lead_idx = tuple(int(i) for i in slices)
                    raw_arr = raw_arr[lead_idx]
                else:
                    raw_arr = _slice_nd_plane(raw_arr, slices)
            else:
                raw_arr = _slice_nd_plane(raw_arr, slices)
        if raw_arr.ndim == 3:
            if raw_arr.shape[2] in (3, 4):
                from ._media_overlays import _axes_imshow_rgba

                clip_on_im = bool(extra_kwargs.pop("clip_on", True))
                req_aspect = extra_kwargs.get("aspect", None)
                return _axes_imshow_rgba(
                    self,  # type: ignore[arg-type]
                    raw_arr,
                    extent=extent,
                    origin=origin,
                    origin_lower=origin_lower,
                    interpolation=interpolation,
                    transform=transform,
                    alpha=float(alpha),
                    label=label,
                    zorder=zorder,
                    clip_on=clip_on_im,
                    aspect=req_aspect,
                )
            raise ValueError(
                "imshow() expects a 2D scalar array or 3D RGB/RGBA array with "
                f"3 or 4 channels, got shape {raw_arr.shape}"
            )
        if raw_arr.ndim != 2:
            raise ValueError(
                "imshow() expects a 2D scalar array or 3D RGB/RGBA array "
                f"(or ND array with slices=), got {raw_arr.ndim}D"
            )
        arr = np.asarray(raw_arr, dtype=np.float64)
        orig_low = (
            bool(origin_lower)
            if origin_lower is not None
            else str(origin).strip().lower() == "lower"
        )
        nrows_im, ncols_im = arr.shape
        ext = [float(v) for v in extent] if extent is not None else None
        if ext is None and x_coord_im is not None and y_coord_im is not None:
            x_inc = x_coord_im
            y_inc = y_coord_im
            if x_inc[0] > x_inc[-1]:
                arr = arr[:, ::-1]
                x_inc = x_inc[::-1]
            if y_inc[0] > y_inc[-1]:
                arr = arr[::-1, :]
                y_inc = y_inc[::-1]
            ext = [
                float(x_inc[0]),
                float(x_inc[-1]),
                float(y_inc[0]),
                float(y_inc[-1]),
            ]
            if origin_lower is None and str(origin).strip().lower() == "upper":
                orig_low = True
        if autoformat_im and (x_coord_im is not None or y_coord_im is not None):
            self._maybe_auto_reverse(x_arr=x_coord_im, y_arr=y_coord_im)
        is_geo_ax = self._is_geo_projection()
        if _is_wcs_transform(transform):
            src = arr if orig_low else arr[::-1, :]
            if ext is not None and len(ext) == 4:
                x_1d = np.linspace(ext[0], ext[1], src.shape[1])
                y_1d = np.linspace(ext[2], ext[3], src.shape[0])
            else:
                x_1d = None
                y_1d = None
            px_1d, py_1d, arr = _reproject_wcs_2d_grid(self, x_1d, y_1d, src, transform)
            ext = [float(px_1d[0]), float(px_1d[-1]), float(py_1d[0]), float(py_1d[-1])]
            orig_low = True
        elif is_geo_ax:
            # On GeoAxes, Rust defaults extent=None to global [-180, 180, -90, 90].
            # Match Cartopy/UltraPlot: respect extent and transform so small arrays aren't stretched globally.
            if ext is None:
                geo_kind, geo_lonlim, geo_latlim = self._geo_projection_info()
                is_cyl = geo_kind in (
                    "equirectangular",
                    "platecarree",
                    "cyl",
                    "cylindrical",
                )
                if transform is not None:
                    t_name = f"{type(transform).__name__} {transform}".lower()
                    is_t_platecarree = (
                        ("platecarree" in t_name)
                        or ("cyl" in t_name)
                        or ("equirectangular" in t_name)
                    )
                    if is_t_platecarree and not is_cyl:
                        ext = [-180.0, 180.0, -90.0, 90.0]
                    elif not is_t_platecarree and not is_cyl:
                        # Projected CRS meters (e.g. transform=ax.projection on LCC): pixel coords are tiny in degrees
                        ext = [-0.001, 0.001, -0.001, 0.001]
                    else:
                        ext = [-0.5, float(ncols_im) - 0.5, -0.5, float(nrows_im) - 0.5]
                else:
                    if self._is_inset and geo_lonlim is None and geo_latlim is None:
                        # Let the renderer use the full map for an unreferenced
                        # inset raster. Pixel indices are not lon/lat bounds.
                        ext = None
                    elif is_cyl:
                        ext = [-0.5, float(ncols_im) - 0.5, -0.5, float(nrows_im) - 0.5]
                    elif geo_lonlim is not None and geo_latlim is not None:
                        ext = [
                            geo_lonlim[0],
                            geo_lonlim[1],
                            geo_latlim[0],
                            geo_latlim[1],
                        ]
                    else:
                        ext = [-0.5, float(ncols_im) - 0.5, -0.5, float(nrows_im) - 0.5]
        else:
            # CartesianAxes imshow: default origin='upper' inverts y-axis (0 at top, nrows-1 at bottom)
            # and sets equal aspect unless explicitly overridden.
            if not orig_low:
                if ext is None:
                    ext = [-0.5, float(ncols_im) - 0.5, float(nrows_im) - 0.5, -0.5]
                    if not self._user_ylim and not self._user_invert_y:
                        self._invert_y = True
                        self._handle.format_axes(self._id, invert_y=True)
                elif len(ext) == 4 and ext[2] > ext[3]:
                    if not self._user_ylim and not self._user_invert_y:
                        self._invert_y = True
                        self._handle.format_axes(self._id, invert_y=True)
            req_aspect = extra_kwargs.get("aspect", None)
            if req_aspect is not None:
                self._handle.format_axes(self._id, aspect=req_aspect)
            elif not self._user_aspect and not self._wcs_frame:
                self._handle.format_axes(self._id, aspect=1.0)

        # inbounds=True: compute auto vmin/vmax from the visible slice inside xlim/ylim
        arr_for_style = arr
        eff_inbounds = bool(inbounds) if inbounds is not None else False
        if eff_inbounds and not is_geo_ax and (self._user_xlim or self._user_ylim):
            ex0, ex1, ey0, ey1 = (
                ext
                if (ext is not None and len(ext) == 4)
                else [-0.5, float(ncols_im) - 0.5, -0.5, float(nrows_im) - 0.5]
            )
            xc = np.linspace(ex0, ex1, ncols_im)
            yc = np.linspace(ey0, ey1, nrows_im)
            xmask = np.ones(ncols_im, dtype=bool)
            ymask = np.ones(nrows_im, dtype=bool)
            if self._user_xlim:
                xlo, xhi = self.get_xlim()
                xmask = (xc >= min(xlo, xhi)) & (xc <= max(xlo, xhi))
            if self._user_ylim:
                ylo, yhi = self.get_ylim()
                ymask = (yc >= min(ylo, yhi)) & (yc <= max(ylo, yhi))
            if np.any(xmask) and np.any(ymask):
                arr_for_style = arr[np.ix_(ymask, xmask)]

        mappable = self._resolve_2d_style(
            arr_for_style,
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
            default_discrete=False,
        )
        if auto_cbar_label is not None:
            mappable.cbar_label = auto_cbar_label
        arr = np.ascontiguousarray(arr, dtype=np.float64)
        self._handle.add_image(
            self._id,
            arr,
            extent=ext,
            colormap=mappable.colormap,
            vmin=mappable.vmin,
            vmax=mappable.vmax,
            origin_lower=orig_low,
            interpolation=interpolation,
            alpha=float(alpha),
            label=label,
            zorder=_coerce_zorder(zorder),
        )
        if labels:
            eff_ext = (
                ext
                if (ext is not None and len(ext) == 4)
                else [-0.5, float(ncols_im) - 0.5, -0.5, float(nrows_im) - 0.5]
            )
            ex0, ex1, ey0, ey1 = eff_ext
            x_centers = ex0 + (np.arange(ncols_im, dtype=np.float64) + 0.5) * (
                ex1 - ex0
            ) / float(max(1, ncols_im))
            if orig_low:
                y_centers = ey0 + (np.arange(nrows_im, dtype=np.float64) + 0.5) * (
                    ey1 - ey0
                ) / float(max(1, nrows_im))
            else:
                y_centers = ey1 + (np.arange(nrows_im, dtype=np.float64) + 0.5) * (
                    ey0 - ey1
                ) / float(max(1, nrows_im))
            self._annotate_2d_cells(
                arr,
                x_centers,
                y_centers,
                mappable,
                alpha=float(alpha),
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
