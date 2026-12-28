"""Filled triangular contours (`tricontourf`) and 3D surfaces (`plot_surface`) for Plotato Axes."""

from __future__ import annotations

from typing import TYPE_CHECKING
from ._typing import (
    ArrayLike,
    ColorLike,
    ColorSequence,
    ColormapLike,
    DataContainer,
    DataKeyOrArray,
    GuidePlacement,
    LevelsLike,
    NormLike,
    TransformLike,
)
import numpy as np
from ._axes_helpers import (
    Mappable,
    _coerce_zorder,
    _unwrap_plotato_spec,
)

if TYPE_CHECKING:
    pass


if TYPE_CHECKING:
    from ._typing_protocols import _AxesMixinHost as _MixinBase
else:
    _MixinBase = object


class _Axes2DTricontourfMixin(_MixinBase):
    """Filled triangular contours (`tricontourf`) and 3D surfaces (`plot_surface`) for Plotato Axes."""

    def tricontourf(
        self,
        *args: object,
        z: DataKeyOrArray | None = None,
        levels: LevelsLike | None = None,
        triangles: DataKeyOrArray | None = None,
        data: DataContainer | None = None,
        cmap: ColormapLike | None = None,
        colormap: ColormapLike | None = None,
        colors: ColorLike | ColorSequence | None = None,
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
        values: LevelsLike | None = None,
        discrete: bool | None = None,
        robust: bool | float | tuple[float, float] | None = None,
        symmetric: bool = False,
        positive: bool = False,
        negative: bool = False,
        nozero: bool = False,
        extend: str | None = None,
        labels: bool = False,
        labels_kw: dict[str, object] | None = None,
        inbounds: bool | None = None,
        autoformat: bool = True,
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
        r"""Draw filled contour bands on an unstructured 2D triangular mesh.

        Computes filled contour polygons between consecutive ``levels`` over an
        explicit or auto-Delaunay triangular grid ``(x, y, z)``, returning a
        discrete :class:`~plotato.axes.Mappable`.

        Parameters
        ----------
        *args : Any
            Positional ``(x, y, z[, levels])``, ``(x, y, triangles, z[, levels])``,
            or ``(triangulation, z[, levels])`` arguments.
        z : 1D array-like, str, or None, optional
            Scalar nodal values of length ``N`` (or column name in ``data``).
        levels : int, sequence of float, or None, optional
            Number of contour intervals or explicit monotonic threshold values.
        triangles : 2D array-like of int of shape ``(T, 3)`` or None, optional
            Zero-based triangle vertex indices; auto-triangulated via Delaunay
            when ``None``.
        data : DataFrame or mapping of str to array-like, optional
            Container resolving string keys for ``x``, ``y``, and ``z``.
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
            Diverging center value for two-slope normalization.
        norm : Normalize, str, or None, optional
            Color normalizer instance or name (e.g. ``'log'``, ``LogNorm``).
        norm_kw : dict of str to Any or None, optional
            Keyword arguments forwarded when building a named ``norm``.
        values : sequence of float or None, optional
            UltraPlot alias for explicit contour threshold levels.
        discrete : bool or None, optional
            Whether to quantize colorbar ticks/bands discretely.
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
            Shade out-of-range regions and add matching colorbar extension caps.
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
            Additional filled triangular contour keyword arguments.

        Returns
        -------
        Mappable
            Discrete contour handle usable with ``colorbar(...)``.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> rng = np.random.default_rng(18)
        >>> x = rng.uniform(-2.0, 2.0, size=140)
        >>> y = rng.uniform(-2.0, 2.0, size=140)
        >>> z = np.sin(x) * np.cos(y) + 0.4 * np.exp(-0.5 * (x ** 2 + y ** 2))
        >>> fig, ax = plt.subplots(refwidth=4.0, refheight=3.4)
        >>> ax.tricontourf(x, y, z, levels=10, cmap="viridis", colorbar="r",
        ...                colorbar_kw={"label": "Temperature ($T$, K)"})
        >>> ax.format(xlabel="East ($x$, m)", ylabel="North ($y$, m)")
        >>> fig.save("tricontourf_temp.svg")
        """
        x_arr, y_arr, z_arr, tri_val, pos_levels = self._parse_tri_args(
            args, z=z, triangles=triangles, data=data, allow_levels_pos=True
        )
        if levels is None and pos_levels is not None:
            levels = pos_levels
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
            default_discrete=True,
        )
        eff_levels = mappable.levels if mappable.levels is not None else levels
        self._handle.add_tricontour(
            self._id,
            x_arr,
            y_arr,
            z_arr,
            triangles=tri_val,
            levels=eff_levels,
            filled=True,
            colormap=mappable.colormap,
            vmin=mappable.vmin,
            vmax=mappable.vmax,
            linewidth=1.0,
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

    def plot_surface(
        self,
        X: ArrayLike,
        Y: ArrayLike,
        Z: ArrayLike,
        *,
        cmap: ColormapLike | None = None,
        colormap: ColormapLike | None = None,
        vmin: float | None = None,
        vmax: float | None = None,
        norm: NormLike | None = None,
        wireframe: bool = False,
        alpha: float = 1.0,
        label: str | None = None,
        facecolors: ColorLike | ColorSequence | None = None,
        shade: object = None,
        lightsource: object = None,
        azdeg: float = 315.0,
        altdeg: float = 45.0,
        multidirectional: bool = True,
        vert_exag: float = 1.0,
        blend_mode: str = "soft",
        fraction: float = 1.0,
        colorbar: GuidePlacement = False,
        colorbar_kw: dict[str, object] | None = None,
    ) -> Mappable:
        r"""Plot a 3D surface mesh on ``(X, Y, Z)`` with optional hillshading or ``facecolors``.

        Renders a 3D gridded elevation/scalar surface through Plotato's native
        3D mesh Z-buffer. Supports smooth colormap shading, custom per-vertex
        ``facecolors``, or full hillshaded relief draping when ``shade=True``
        or ``lightsource`` is provided.

        Parameters
        ----------
        X : 1D or 2D array-like
            Horizontal x-coordinates matching ``Z.shape`` (or 1D vector of
            length ``ncols``).
        Y : 1D or 2D array-like
            Horizontal y-coordinates matching ``Z.shape`` (or 1D vector of
            length ``nrows``).
        Z : 2D array-like
            Surface height values of shape ``(nrows, ncols)``.
        cmap : str, Colormap, or None, optional
            Colormap mapping surface height ``Z`` to vertex colors.
        colormap : str, Colormap, or None, optional
            Long alias for ``cmap`` specifying the colormap.
        vmin : float or None, optional
            Lower height bound for color normalization.
        vmax : float or None, optional
            Upper height bound for color normalization.
        norm : Normalize, str, or None, optional
            Color normalizer instance or name applied to ``Z``.
        wireframe : bool, default False
            If ``True``, overlay subtle 3D mesh wireframe grid lines.
        alpha : float, default 1.0
            Surface opacity in ``[0, 1]``.
        label : str or None, optional
            Optional legend label for the 3D surface.
        facecolors : 3D array-like of shape ``(nrows, ncols, 3|4)`` or None, optional
            Explicit per-cell/vertex RGB or RGBA color array draped directly
            onto the surface mesh.
        shade : bool, str, or None, optional
            Enable relief hillshading on the surface (``True``, ``'swiss'``, or
            ``'horn'`` delegates to :meth:`drape_terrain`).
        lightsource : LightSource or None, optional
            Preconfigured :class:`~plotato.terrain.LightSource` instance
            controlling hillshade illumination.
        azdeg : float, default 315.0
            Primary illumination azimuth in degrees clockwise from north when
            shading is active.
        altdeg : float, default 45.0
            Primary illumination altitude angle above the horizon in degrees.
        multidirectional : bool, default True
            Use Swiss multi-directional shading when ``shade`` is active.
        vert_exag : float, default 1.0
            Vertical exaggeration factor for hillshade gradient computation.
        blend_mode : {'hsv', 'overlay', 'soft', 'multiply'}, default 'soft'
            Blending mode combining hillshade illumination with surface colors.
        fraction : float, default 1.0
            Shading contrast intensity multiplier.
        colorbar : bool, str, or None, default False
            If truthy (or location string like ``'r'``), attach a colorbar for
            the surface height colormap.
        colorbar_kw : dict of str to Any or None, optional
            Extra keyword arguments forwarded to ``self.colorbar()``.

        Returns
        -------
        Mappable
            Color-mapped surface handle usable with ``colorbar(...)``.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> x = np.linspace(-3.0, 3.0, 36)
        >>> y = np.linspace(-3.0, 3.0, 36)
        >>> X, Y = np.meshgrid(x, y)
        >>> Z = np.sin(np.hypot(X, Y)) / np.maximum(0.4, np.hypot(X, Y))
        >>> fig, ax = plt.subplots(proj="3d", refwidth=4.2, refheight=3.6)
        >>> ax.plot_surface(X, Y, Z, cmap="viridis", wireframe=False, colorbar="r",
        ...                 colorbar_kw={"label": "Amplitude ($z$)"})
        >>> ax.view_init(elev=28.0, azim=-45.0)
        >>> fig.save("plot_surface_sinc.svg")
        """
        self._is_3d = True
        z_arr = np.asarray(Z, dtype=np.float64)
        raw_cmap = cmap if cmap is not None else colormap

        # Shaded relief color draping when `lightsource` is given or `shade` requests hillshading.
        want_hillshade = lightsource is not None or (
            isinstance(shade, str)
            and shade.strip().lower() in ("hillshade", "swiss", "relief", "terrain")
        )
        if facecolors is None and want_hillshade:
            use_multi = multidirectional
            if isinstance(shade, str) and shade.strip().lower() == "swiss":
                use_multi = True
            return self.drape_terrain(
                X,
                Y,
                z_arr,
                cmap=raw_cmap if raw_cmap is not None else "topo_hypsometric",
                azdeg=azdeg,
                altdeg=altdeg,
                multidirectional=use_multi,
                lightsource=lightsource,
                vert_exag=vert_exag,
                blend_mode=blend_mode,
                fraction=fraction,
                vmin=vmin,
                vmax=vmax,
                norm=norm,
                wireframe=wireframe,
                alpha=alpha,
                colorbar=colorbar,
                colorbar_kw=colorbar_kw,
                label=label,
            )

        vertex_colors_flat: np.ndarray | None = None
        if facecolors is not None:
            fc = np.asarray(facecolors)
            nrows, ncols = z_arr.shape
            if fc.ndim == 3 and fc.shape[2] in (3, 4):
                fc_f = (
                    fc.astype(np.float64) / 255.0
                    if fc.dtype == np.uint8
                    else fc.astype(np.float64, copy=False)
                )
                if fc_f.shape[:2] == (nrows, ncols):
                    rgba = np.ones((nrows, ncols, 4), dtype=np.float64)
                    rgba[:, :, : fc_f.shape[2]] = np.clip(fc_f, 0.0, 1.0)
                    vertex_colors_flat = rgba.reshape(nrows * ncols, 4)
                elif fc_f.shape[:2] == (nrows - 1, ncols - 1):
                    # Smoothly average per-quad facecolors to grid vertices.
                    acc = np.zeros((nrows, ncols, 4), dtype=np.float64)
                    cnt = np.zeros((nrows, ncols, 1), dtype=np.float64)
                    pad = np.ones((nrows - 1, ncols - 1, 4), dtype=np.float64)
                    pad[:, :, : fc_f.shape[2]] = np.clip(fc_f, 0.0, 1.0)
                    acc[:-1, :-1] += pad
                    acc[:-1, 1:] += pad
                    acc[1:, :-1] += pad
                    acc[1:, 1:] += pad
                    cnt[:-1, :-1] += 1.0
                    cnt[:-1, 1:] += 1.0
                    cnt[1:, :-1] += 1.0
                    cnt[1:, 1:] += 1.0
                    vertex_colors_flat = (acc / np.maximum(cnt, 1.0)).reshape(
                        nrows * ncols, 4
                    )
                else:
                    raise ValueError(
                        f"facecolors spatial shape {fc.shape[:2]} incompatible with Z shape {z_arr.shape}"
                    )
            elif (
                fc.ndim == 2 and fc.shape[0] == nrows * ncols and fc.shape[1] in (3, 4)
            ):
                fc_f = (
                    fc.astype(np.float64) / 255.0
                    if fc.dtype == np.uint8
                    else fc.astype(np.float64, copy=False)
                )
                rgba = np.ones((nrows * ncols, 4), dtype=np.float64)
                rgba[:, : fc_f.shape[1]] = np.clip(fc_f, 0.0, 1.0)
                vertex_colors_flat = rgba
            else:
                raise ValueError(
                    f"facecolors shape {fc.shape} incompatible with Z shape {z_arr.shape}"
                )

        if norm is not None:
            self._handle.format_axes(self._id, color_norm=_unwrap_plotato_spec(norm))
            norm_vmin = getattr(norm, "vmin", None)
            if vmin is None and norm_vmin is not None:
                vmin = float(norm_vmin)
            norm_vmax = getattr(norm, "vmax", None)
            if vmax is None and norm_vmax is not None:
                vmax = float(norm_vmax)

        resolved_cmap = self._register_cmap(raw_cmap) if raw_cmap is not None else None
        mappable = self._record_mappable(z_arr, resolved_cmap, vmin, vmax)
        if norm is not None:
            mappable.norm = norm
        self._handle.add_surface3d(
            self._id,
            X,
            Y,
            z_arr,
            colormap=mappable.colormap,
            vmin=mappable.vmin,
            vmax=mappable.vmax,
            wireframe=bool(wireframe),
            alpha=float(alpha),
            label=label,
            vertex_colors=vertex_colors_flat,
        )
        self._maybe_add_guides(
            mappable,
            colorbar=colorbar,
            colorbar_kw=colorbar_kw,
        )
        return mappable
