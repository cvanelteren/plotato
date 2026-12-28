"""Unstructured triangulation parsing, `tripcolor`, and `tricontour` for Plotato Axes."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any
from collections.abc import Sequence
from ._typing import (
    ColorLike,
    ColorSequence,
    ColormapLike,
    DataContainer,
    DataKeyOrArray,
    GuidePlacement,
    LabelLike,
    LevelsLike,
    LineStyleLike,
    NormLike,
    TransformLike,
)
import numpy as np
from ._axes_helpers import (
    Mappable,
    _coerce_zorder,
    _is_duck_xarray_dataarray,
)

if TYPE_CHECKING:
    pass


if TYPE_CHECKING:
    from ._typing_protocols import _AxesMixinHost as _MixinBase
else:
    _MixinBase = object


class _Axes2DTriMixin(_MixinBase):
    """Unstructured triangulation parsing, `tripcolor`, and `tricontour` for Plotato Axes."""

    def _parse_tri_args(
        self,
        args: tuple[Any, ...],
        *,
        z: object = None,
        triangles: DataKeyOrArray | None = None,
        data: DataContainer | None = None,
        facecolors: ColorLike | ColorSequence | None = None,
        allow_levels_pos: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, Any, Any]:
        """Parse Matplotlib/UltraPlot triangular plot positional arguments."""
        eff = list(args)
        if data is not None:
            eff = [data[a] if (isinstance(a, str) and a in data) else a for a in eff]
        if z is not None and isinstance(z, str) and data is not None and z in data:
            z = data[z]

        pos_levels = None
        if (
            len(eff) >= 1
            and hasattr(eff[0], "x")
            and hasattr(eff[0], "y")
            and hasattr(eff[0], "triangles")
        ):
            tri_obj = eff[0]
            x_val, y_val = getattr(tri_obj, "x"), getattr(tri_obj, "y")
            triangles = (
                getattr(tri_obj, "triangles") if triangles is None else triangles
            )
            if len(eff) >= 2:
                z_val = eff[1]
                if allow_levels_pos and len(eff) >= 3:
                    pos_levels = eff[2]
            elif z is not None:
                z_val = z
            elif facecolors is not None:
                z_val = facecolors
            else:
                raise TypeError("Triangular plot requires z values or facecolors")
        elif self._is_ternary and len(eff) >= 4:
            x_val, y_val = self._project_ternary(eff[0], eff[1], eff[2])
            z_val = eff[3]
            if len(eff) >= 5:
                if allow_levels_pos:
                    pos_levels = eff[4]
                elif triangles is None:
                    triangles = eff[4]
        elif len(eff) >= 3:
            x_val, y_val, z_val = eff[0], eff[1], eff[2]
            if len(eff) >= 4:
                if allow_levels_pos:
                    pos_levels = eff[3]
                elif triangles is None:
                    triangles = eff[3]
        else:
            raise TypeError(
                f"Expected (triangulation, z, ...) or (x, y, z, ...), got {len(eff)} positional args"
            )

        if _is_duck_xarray_dataarray(x_val):
            x_val = getattr(x_val, "values")
        if _is_duck_xarray_dataarray(y_val):
            y_val = getattr(y_val, "values")
        if _is_duck_xarray_dataarray(z_val):
            z_val = getattr(z_val, "values")
        return (
            np.asarray(x_val, dtype=np.float64),
            np.asarray(y_val, dtype=np.float64),
            np.asarray(z_val, dtype=np.float64),
            triangles,
            pos_levels,
        )

    def tripcolor(
        self,
        *args: object,
        z: DataKeyOrArray | None = None,
        triangles: DataKeyOrArray | None = None,
        data: DataContainer | None = None,
        facecolors: ColorLike | ColorSequence | None = None,
        cmap: ColormapLike | None = None,
        colormap: ColormapLike | None = None,
        colors: ColorLike | ColorSequence | None = None,
        cmap_kw: dict[str, Any] | None = None,
        sequential: bool = False,
        cyclic: bool = False,
        diverging: bool | None = None,
        qualitative: bool = False,
        vmin: float | None = None,
        vmax: float | None = None,
        vcenter: float | None = None,
        norm: NormLike | None = None,
        norm_kw: dict[str, Any] | None = None,
        levels: LevelsLike | None = None,
        values: LevelsLike | None = None,
        discrete: bool | None = None,
        robust: bool | float | tuple[float, float] | None = None,
        symmetric: bool = False,
        positive: bool = False,
        negative: bool = False,
        nozero: bool = False,
        extend: str | None = None,
        edgecolor: str | None = None,
        edgecolors: str | None = None,
        edgewidth: float | None = None,
        linewidths: float | None = None,
        inbounds: bool | None = None,
        autoformat: bool = True,
        transform: TransformLike | None = None,
        alpha: float = 1.0,
        label: str | None = None,
        labels: bool | LabelLike | None = None,
        zorder: float | None = None,
        colorbar: GuidePlacement | None = None,
        colorbar_kw: dict[str, Any] | None = None,
        legend: GuidePlacement | None = None,
        legend_kw: dict[str, Any] | None = None,
        **extra_kwargs: object,
    ) -> Mappable:
        r"""Plot a pseudocolor shading of an unstructured 2D triangular mesh.

        Shades each triangle of an explicit ``(x, y, z, triangles=...)`` or
        auto-Delaunay unstructured mesh by per-vertex or per-triangle scalar
        values ``z`` (or ``facecolors``), returning a :class:`~plotato.axes.Mappable`.

        Parameters
        ----------
        *args : Any
            Positional ``(x, y, z)``, ``(x, y, triangles, z)``, or
            ``(triangulation, z)`` vertex coordinates, optional connectivity,
            and scalar field values.
        z : 1D array-like, str, or None, optional
            Scalar values at vertices (length ``N``) or triangle faces (length
            ``T``), or column name in ``data``.
        triangles : 2D array-like of int of shape ``(T, 3)`` or None, optional
            Zero-based triangle vertex indices; auto-triangulated via Delaunay
            when ``None``.
        data : DataFrame or mapping of str to array-like, optional
            Container resolving string keys for ``x``, ``y``, and ``z``.
        facecolors : 1D array-like of float or None, optional
            Explicit per-triangle scalar values (length ``T``) overriding
            vertex averaging.
        cmap : str, Colormap, or None, optional
            Colormap name or :class:`~plotato.colors.Colormap` instance.
        colormap : str, Colormap, or None, optional
            Long alias for ``cmap`` specifying the colormap.
        colors : sequence of str or None, optional
            Explicit color list constructing a discrete colormap.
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
            Lower normalization bound for scalar values.
        vmax : float or None, optional
            Upper normalization bound for scalar values.
        vcenter : float or None, optional
            Diverging midpoint for two-slope color normalization.
        norm : Normalize, str, or None, optional
            Color normalizer instance or name (e.g. ``'log'``, ``LogNorm``).
        norm_kw : dict of str to Any or None, optional
            Keyword arguments forwarded when building a named ``norm``.
        levels : int, sequence of float, or None, optional
            Discrete level count or explicit monotonic level boundaries.
        values : sequence of float or None, optional
            UltraPlot alias for discrete level centers.
        discrete : bool or None, optional
            Whether to quantize colors into discrete bands.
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
        edgecolor : str or None, optional
            Triangle edge outline color (overridden by ``edgecolors``).
        edgecolors : str or None, optional
            Matplotlib plural alias for ``edgecolor``.
        edgewidth : float or None, optional
            Triangle outline stroke width in points.
        linewidths : float or None, optional
            Matplotlib plural alias for ``edgewidth`` in points.
        inbounds : bool or None, optional
            Restrict color auto-scaling to triangles inside explicit axes
            bounds.
        autoformat : bool, default True
            Automatically apply DataFrame/xarray axis labels.
        transform : Transform or str or None, optional
            Source coordinate transform or geographic CRS.
        alpha : float, default 1.0
            Triangle fill opacity in ``[0, 1]``.
        label : str or None, optional
            Optional legend label for the mesh layer.
        labels : bool, str, or None, optional
            Optional numeric cell label directive (``True`` or format string).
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
            Additional unstructured mesh styling keyword arguments.

        Returns
        -------
        Mappable
            Color-mapped handle usable with ``colorbar(...)``.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> rng = np.random.default_rng(12)
        >>> x = rng.uniform(-2.0, 2.0, size=90)
        >>> y = rng.uniform(-2.0, 2.0, size=90)
        >>> z = np.exp(-0.5 * (x ** 2 + y ** 2)) * np.cos(x)
        >>> fig, ax = plt.subplots(refwidth=4.0, refheight=3.4)
        >>> ax.tripcolor(x, y, z, cmap="viridis", edgecolor="#ffffff", edgewidth=0.3, colorbar="r",
        ...              colorbar_kw={"label": "Field ($u$)"})
        >>> ax.format(xlabel="Position ($x$, m)", ylabel="Position ($y$, m)")
        >>> fig.save("tripcolor_fem_field.svg")
        """
        x_arr, y_arr, z_arr, tri_val, _ = self._parse_tri_args(
            args,
            z=z,
            triangles=triangles,
            data=data,
            facecolors=facecolors,
            allow_levels_pos=False,
        )
        mappable = self._resolve_2d_style(
            z_arr,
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
        mappable._array = z_arr
        self._handle.add_tripcolor(
            self._id,
            x_arr,
            y_arr,
            z_arr,
            triangles=tri_val,
            colormap=mappable.colormap,
            vmin=mappable.vmin,
            vmax=mappable.vmax,
            edgecolor=edgecolor if edgecolor is not None else edgecolors,
            edgewidth=edgewidth if edgewidth is not None else linewidths,
            alpha=float(alpha),
            label=label,
            zorder=_coerce_zorder(zorder),
        )
        self._maybe_add_guides(
            mappable,
            colorbar=colorbar,
            colorbar_kw=colorbar_kw,
            legend=legend,
            legend_kw=legend_kw,
        )
        return mappable

    def tricontour(
        self,
        *args: object,
        z: DataKeyOrArray | None = None,
        levels: LevelsLike | None = None,
        triangles: DataKeyOrArray | None = None,
        data: DataContainer | None = None,
        cmap: ColormapLike | None = None,
        colormap: ColormapLike | None = None,
        cmap_kw: dict[str, Any] | None = None,
        color: str | None = None,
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
        norm_kw: dict[str, Any] | None = None,
        values: LevelsLike | None = None,
        discrete: bool | None = None,
        robust: bool | float | tuple[float, float] | None = None,
        symmetric: bool = False,
        positive: bool = False,
        negative: bool = False,
        nozero: bool = False,
        extend: str | None = None,
        linewidths: float = 1.3,
        linewidth: float | None = None,
        lw: float | None = None,
        labels: bool = False,
        labels_kw: dict[str, Any] | None = None,
        inbounds: bool | None = None,
        autoformat: bool = True,
        transform: TransformLike | None = None,
        alpha: float = 1.0,
        label: str | None = None,
        zorder: float | None = None,
        colorbar: GuidePlacement | None = None,
        colorbar_kw: dict[str, Any] | None = None,
        legend: GuidePlacement | None = None,
        legend_kw: dict[str, Any] | None = None,
        **extra_kwargs: object,
    ) -> Mappable:
        r"""Draw isoline contours on an unstructured 2D triangular mesh.

        Traces linear isolines across triangles of an explicit or auto-Delaunay
        mesh ``(x, y, z)``, supporting colormapped or uniform strokes, custom
        linestyles, and inline contour labels.

        Parameters
        ----------
        *args : Any
            Positional ``(x, y, z[, levels])``, ``(x, y, triangles, z[, levels])``,
            or ``(triangulation, z[, levels])`` arguments.
        z : 1D array-like, str, or None, optional
            Scalar nodal values of length ``N`` (or column name in ``data``).
        levels : int, sequence of float, or None, optional
            Number of automatically chosen levels or explicit monotonic contour
            thresholds.
        triangles : 2D array-like of int of shape ``(T, 3)`` or None, optional
            Zero-based vertex indices per triangle; auto-triangulated via
            Delaunay when ``None``.
        data : DataFrame or mapping of str to array-like, optional
            Container resolving string keys for ``x``, ``y``, and ``z``.
        cmap : str, Colormap, or None, optional
            Colormap mapping contour level values to stroke colors.
        colormap : str, Colormap, or None, optional
            Long alias for ``cmap`` specifying the colormap.
        cmap_kw : dict of str to Any or None, optional
            Keyword arguments forwarded to :class:`~plotato.colors.Colormap`.
        color : str or None, optional
            Uniform stroke color for all triangular isolines.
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
            Line dash style or per-level sequence of dash styles.
        vmin : float or None, optional
            Lower normalization bound for contour levels.
        vmax : float or None, optional
            Upper normalization bound for contour levels.
        vcenter : float or None, optional
            Diverging center value for two-slope normalization.
        norm : Normalize, str, or None, optional
            Color normalizer instance or name (e.g. ``'log'``, ``LogNorm``).
        norm_kw : dict of str to Any or None, optional
            Keyword arguments forwarded when building a named ``norm``.
        values : sequence of float or None, optional
            UltraPlot alias for explicit contour threshold levels.
        discrete : bool or None, optional
            Whether to attach discrete bands to the returned mappable.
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
            Out-of-range colorbar extension arrows.
        linewidths : float, default 1.3
            Isoline stroke width in points.
        linewidth : float or None, optional
            Singular alias overriding ``linewidths`` in points.
        lw : float or None, optional
            Short alias overriding ``linewidths`` in points.
        labels : bool, default False
            If ``True``, overlay inline numeric contour labels via
            :meth:`clabel`.
        labels_kw : dict of str to Any or None, optional
            Extra keyword arguments forwarded to :meth:`clabel`.
        inbounds : bool or None, optional
            Restrict level auto-ranging to vertices inside explicit axes bounds.
        autoformat : bool, default True
            Automatically apply DataFrame/xarray axis labels.
        transform : Transform or str or None, optional
            Source coordinate transform or geographic CRS.
        alpha : float, default 1.0
            Isoline opacity in ``[0, 1]``.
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
            Additional triangular contour keyword arguments.

        Returns
        -------
        Mappable
            Color-mapped contour handle usable with ``clabel(...)`` and
            ``colorbar(...)``.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> rng = np.random.default_rng(14)
        >>> x = rng.uniform(-2.0, 2.0, size=120)
        >>> y = rng.uniform(-2.0, 2.0, size=120)
        >>> z = np.exp(-0.4 * (x ** 2 + y ** 2))
        >>> fig, ax = plt.subplots(refwidth=4.0, refheight=3.4)
        >>> ax.tricontour(x, y, z, levels=8, cmap="plasma", linewidths=1.4, colorbar="r")
        >>> ax.format(xlabel="East ($x$, m)", ylabel="North ($y$, m)")
        >>> fig.save("tricontour_field.svg")
        """
        x_arr, y_arr, z_arr, tri_val, pos_levels = self._parse_tri_args(
            args, z=z, triangles=triangles, data=data, allow_levels_pos=True
        )
        if levels is None and pos_levels is not None:
            levels = pos_levels
        eff_cmap = cmap if cmap is not None else colormap
        if eff_cmap is None and (color is not None or colors is not None):
            eff_cmap = self._resolve_monochrome_contour_cmap(color, colors, linestyles)
        mappable = self._resolve_2d_style(
            z_arr,
            cmap=eff_cmap,
            colormap=None,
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
        eff_levels = mappable.levels if mappable.levels is not None else levels
        eff_lw = (
            linewidth
            if linewidth is not None
            else (lw if lw is not None else linewidths)
        )
        tri_record = {
            "kind": "tricontour",
            "x": x_arr,
            "y": y_arr,
            "z": z_arr,
            "triangles": tri_val,
            "levels": eff_levels,
            "colormap": mappable.colormap,
            "vmin": mappable.vmin,
            "vmax": mappable.vmax,
        }
        self._last_tricontour_data = tri_record
        mappable._tricontour_data = tri_record
        self._handle.add_tricontour(
            self._id,
            x_arr,
            y_arr,
            z_arr,
            triangles=tri_val,
            levels=eff_levels,
            filled=False,
            colormap=mappable.colormap,
            vmin=mappable.vmin,
            vmax=mappable.vmax,
            linewidth=float(eff_lw),
            alpha=float(alpha),
            label=label,
            zorder=_coerce_zorder(zorder),
        )
        if labels:
            self.clabel(mappable, **(dict(labels_kw) if labels_kw is not None else {}))
        self._maybe_add_guides(
            mappable,
            colorbar=colorbar,
            colorbar_kw=colorbar_kw,
            legend=legend,
            legend_kw=legend_kw,
        )
        return mappable
