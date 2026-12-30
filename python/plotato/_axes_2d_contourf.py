"""Filled contour method (`contourf`) for Plotato Axes."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING
import numpy as np
from ._axes_helpers import (
    Mappable,
    _coerce_zorder,
    _format_xarray_label,
    _is_duck_xarray_dataarray,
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
from .colors import Colormap

if TYPE_CHECKING:
    pass


if TYPE_CHECKING:
    from ._typing_protocols import _AxesMixinHost as _MixinBase
else:
    _MixinBase = object


class _Axes2DContourfMixin(_MixinBase):
    """Filled contour method (`contourf`) for Plotato Axes."""

    def contourf(
        self,
        *args: ArrayLike | LevelsLike | str,
        z: DataKeyOrArray | None = None,
        data: DataContainer | None = None,
        levels: LevelsLike | None = None,
        values: LevelsLike | None = None,
        discrete: bool | None = None,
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
        robust: bool | float | tuple[float, float] | None = None,
        symmetric: bool = False,
        positive: bool = False,
        negative: bool = False,
        nozero: bool = False,
        extend: ExtendKind | str | None = None,
        globe: bool = False,
        edgecolor: ColorLike | None = None,
        ec: ColorLike | None = None,
        linewidth: float | None = None,
        lw: float | None = None,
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
        r"""Draw filled contour bands for a 2D scalar field ``Z(X, Y)``.

        Computes filled marching-squares polygon bands between consecutive
        ``levels``, returning a discrete :class:`~plotato.axes.Mappable` that
        pairs seamlessly with colorbars and optional inline contour labels.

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
            Number of contour intervals or explicit monotonically increasing
            threshold sequence.
        values : sequence of float or None, optional
            UltraPlot alias for explicit contour threshold levels.
        discrete : bool or None, optional
            Whether to enforce discrete color bands on the mappable/colorbar.
        cmap : str, Colormap, or None, optional
            Colormap name or :class:`~plotato.colors.Colormap` instance.
        colormap : str, Colormap, or None, optional
            Long alias for ``cmap`` specifying the colormap.
        colors : sequence of str or None, optional
            Explicit per-band fill colors overriding ``cmap``.
        cmap_kw : dict of str to Any or None, optional
            Keyword arguments forwarded to :class:`~plotato.colors.Colormap`.
        sequential : bool, default False
            Force sequential colormap auto-selection.
        cyclic : bool, default False
            Force cyclic colormap auto-selection.
        diverging : bool or None, optional
            Force or disable diverging colormap auto-selection.
        qualitative : bool, default False
            Force qualitative colormap auto-selection.
        vmin : float or None, optional
            Lower normalization bound for contour levels.
        vmax : float or None, optional
            Upper normalization bound for contour levels.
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
            Omit zero from auto-generated contour levels.
        extend : {'neither', 'min', 'max', 'both'} or None, optional
            Shade out-of-range regions below the lowest and/or above the
            highest contour level and add matching colorbar arrow caps.
        globe : bool, default False
            Ensure cyclic longitudinal wrap-around on global geographic grids.
        edgecolor : str or None, optional
            Optional stroke color outlining contour band boundaries.
        ec : str or None, optional
            Short alias for ``edgecolor``.
        linewidth : float or None, optional
            Stroke width in points for optional contour band outlines.
        lw : float or None, optional
            Short alias for ``linewidth`` in points.
        labels : bool, default False
            If ``True``, overlay inline contour level labels via :meth:`clabel`.
        labels_kw : dict of str to Any or None, optional
            Extra keyword arguments forwarded to :meth:`clabel`.
        inbounds : bool or None, optional
            Restrict level auto-ranging to points within explicit axes bounds.
        autoformat : bool, default True
            Automatically apply xarray/DataFrame axis labels and units.
        slices : sequence of (str or int) or None, optional
            Optional slice selectors reducing ND arrays to 2D.
        transform : Transform or str or None, optional
            Source coordinate transform or geographic CRS.
        alpha : float, default 1.0
            Fill opacity of contour bands in ``[0, 1]``.
        label : str or None, optional
            Optional legend label for the filled contour layer.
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
            Additional filled-contour keyword arguments.

        Returns
        -------
        Mappable
            Discrete contour handle usable with ``colorbar(...)`` and
            ``clabel(...)``.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> x = np.linspace(-3.0, 3.0, 60)
        >>> y = np.linspace(-3.0, 3.0, 60)
        >>> X, Y = np.meshgrid(x, y)
        >>> Z = np.sin(0.9 * X) * np.cos(0.9 * Y) + 0.3 * np.exp(-0.4 * (X ** 2 + Y ** 2))
        >>> fig, ax = plt.subplots(refwidth=4.2, refheight=3.4)
        >>> m = ax.contourf(X, Y, Z, levels=11, cmap="viridis", extend="both", colorbar="r",
        ...                 colorbar_kw={"label": "Potential ($\\Phi$, V)"})
        >>> ax.format(xlabel="Position ($x$, m)", ylabel="Position ($y$, m)")
        >>> fig.save("contourf_potential.svg")
        """
        raw_args = list(args)
        if not raw_args and z is not None:
            raw_args = [z]
        if data is not None:
            raw_args = [data[a] if isinstance(a, str) else a for a in raw_args]
        auto_xlabel_f: str | None = None
        auto_ylabel_f: str | None = None
        auto_cbar_label_cf: str | None = None
        if len(raw_args) in (1, 2) and _is_duck_xarray_dataarray(raw_args[0]):
            da0 = raw_args[0]
            dims0 = tuple(getattr(da0, "dims", ()))
            coords0 = getattr(da0, "coords", {})
            if autoformat:
                auto_cbar_label_cf = _format_xarray_label(da0)
            if len(dims0) == 2:
                dim_y, dim_x = dims0[0], dims0[1]
                if autoformat:
                    auto_xlabel_f = (
                        _format_xarray_label(coords0[dim_x], fallback=str(dim_x))
                        if dim_x in coords0
                        else str(dim_x)
                    )
                    auto_ylabel_f = (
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
                        if len(raw_args) == 1:
                            raw_args = [cx, cy, getattr(da0, "values")]
                        else:
                            raw_args = [cx, cy, getattr(da0, "values"), raw_args[1]]
        elif len(raw_args) >= 3 and autoformat:
            if _is_duck_xarray_dataarray(raw_args[0]):
                auto_xlabel_f = _format_xarray_label(raw_args[0])
            if _is_duck_xarray_dataarray(raw_args[1]):
                auto_ylabel_f = _format_xarray_label(raw_args[1])
            if _is_duck_xarray_dataarray(raw_args[2]):
                auto_cbar_label_cf = _format_xarray_label(raw_args[2])
        raw_args = [
            getattr(a, "values") if _is_duck_xarray_dataarray(a) else a
            for a in raw_args
        ]
        if autoformat and (auto_xlabel_f is not None or auto_ylabel_f is not None):
            self._apply_autoformat_labels(auto_xlabel_f, auto_ylabel_f)
        eff_args: tuple[object, ...] = tuple(raw_args)
        if globe and len(eff_args) == 3:
            gx, gy, gz = _wrap_globe_grid(
                np.asarray(eff_args[0], dtype=np.float64),
                np.asarray(eff_args[1], dtype=np.float64),
                np.asarray(eff_args[2], dtype=np.float64),
            )
            eff_args = (gx, gy, gz)
        eff_cmap = cmap if cmap is not None else colormap
        if eff_cmap is None and colors is not None:
            eff_cmap = Colormap(
                [colors, colors]
                if isinstance(colors, str)
                else (
                    list(colors)
                    if isinstance(colors, Sequence)
                    else np.asarray(colors, dtype=object).ravel().tolist()
                )
            )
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
        eff_zorder = _coerce_zorder(zorder)
        mappable = self._contour_impl(
            args=eff_args,
            filled=True,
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
            linewidth=1.0,
            alpha=alpha,
            label=label,
            zorder=eff_zorder,
            colorbar=colorbar,
            colorbar_kw=colorbar_kw,
            legend=legend,
            legend_kw=legend_kw,
            slices=slices,
            transform=transform,
            cbar_label=auto_cbar_label_cf,
            autoformat=autoformat,
        )
        eff_ec = edgecolor if edgecolor is not None else ec
        eff_lw = linewidth if linewidth is not None else lw
        if eff_ec is not None and str(eff_ec).strip().lower() != "none":
            saved_contour_data = self._last_contour_data
            edge_zorder = (eff_zorder + 1) if eff_zorder is not None else None
            self.contour(
                *eff_args,
                levels=mappable.levels,
                color=eff_ec,
                linewidth=float(eff_lw) if eff_lw is not None else 0.8,
                linestyles="solid",
                slices=slices,
                transform=transform,
                alpha=alpha,
                zorder=edge_zorder,
            )
            self._last_mappable = mappable
            if saved_contour_data is not None:
                self._last_contour_data = saved_contour_data
        if labels:
            self.clabel(mappable, **(dict(labels_kw) if labels_kw is not None else {}))
        return mappable
