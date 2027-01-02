"""Terrain drape, 3D scatter/line/trisurf/bar/quiver/contour/voxels, and camera methods for Plotato Axes."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, TYPE_CHECKING, cast
from ._typing import (
    ArrayLike,
    ColorLike,
    ColorSequence,
    ColormapLike,
    GuidePlacement,
    NormLike,
    SizeLike,
)
import numpy as np
from ._axes_helpers import (
    Mappable,
    _coerce_single_color,
)

if TYPE_CHECKING:
    from .axes import Axes


if TYPE_CHECKING:
    from ._typing_protocols import _AxesMixinHost as _MixinBase
else:
    _MixinBase = object


class _Axes2D3DMixin(_MixinBase):
    """Terrain drape, 3D scatter/line/trisurf/bar/quiver/contour/voxels, and camera methods for Plotato Axes."""

    def drape_terrain(
        self,
        X: ArrayLike,
        Y: ArrayLike,
        Z: ArrayLike,
        *,
        cmap: ColormapLike = "topo_hypsometric",
        azdeg: float = 315.0,
        altdeg: float = 45.0,
        multidirectional: bool = True,
        lights: Sequence[Sequence[float]] | None = None,
        lightsource: object = None,
        vert_exag: float = 1.0,
        dx: float | None = None,
        dy: float | None = None,
        blend_mode: str = "soft",
        fraction: float = 1.0,
        vmin: float | None = None,
        vmax: float | None = None,
        norm: NormLike | None = None,
        wireframe: bool = False,
        alpha: float = 1.0,
        colorbar: GuidePlacement = False,
        colorbar_kw: dict[str, object] | None = None,
        label: str | None = None,
    ) -> Mappable:
        r"""Render a 3D elevation surface mesh draped with pure-Rust hillshaded hypsometric relief.

        Combines Horn (1981) or Swiss multi-directional shaded relief with
        split land/ocean hypsometric coloring anchored at sea level (``0 m``),
        draped cleanly onto Plotato's 3D surface mesh across SVG, PDF, CPU PNG,
        and WGPU outputs.

        Parameters
        ----------
        X : 1D or 2D array-like
            Horizontal x-coordinates matching ``Z.shape`` (or 1D vector of
            length ``ncols``).
        Y : 1D or 2D array-like
            Horizontal y-coordinates matching ``Z.shape`` (or 1D vector of
            length ``nrows``).
        Z : 2D array-like
            Elevation or bathymetry array of shape ``(nrows, ncols)`` in meters.
        cmap : str, Colormap, or None, default 'topo_hypsometric'
            Colormap draped onto the terrain surface (pass ``None`` for
            monochrome shaded relief).
        azdeg : float, default 315.0
            Primary illumination azimuth angle in degrees clockwise from north.
        altdeg : float, default 45.0
            Primary illumination altitude angle above the horizon in degrees.
        multidirectional : bool, default True
            Use Swiss-style multi-directional shaded relief (``False`` uses
            single-source Horn shading).
        lights : sequence of sequence of float or None, optional
            Explicit weighted directional lights ``[(azdeg, altdeg, weight), ...]``.
        lightsource : LightSource or None, optional
            Preconfigured :class:`~plotato.terrain.LightSource` instance.
        vert_exag : float, default 1.0
            Vertical exaggeration multiplier for terrain slope computation.
        dx : float or None, optional
            Explicit horizontal grid spacing override along x (auto-inferred
            from ``X`` when ``None``).
        dy : float or None, optional
            Explicit horizontal grid spacing override along y (auto-inferred
            from ``Y`` when ``None``).
        blend_mode : {'hsv', 'overlay', 'soft', 'multiply'}, default 'soft'
            Blend mode combining hillshade illumination with hypsometric colors.
        fraction : float, default 1.0
            Shading contrast intensity in ``[0, inf)``.
        vmin : float or None, optional
            Explicit lower elevation limit for color normalization.
        vmax : float or None, optional
            Explicit upper elevation limit for color normalization.
        norm : Normalize, str, dict, or None, optional
            Explicit color normalizer (defaults to ``SeaLevelNorm(0.0)`` for
            split hypsometric colormaps spanning sea level ``0 m``).
        wireframe : bool, default False
            Overlay subtle 3D wireframe mesh lines on top of the draped relief.
        alpha : float, default 1.0
            Surface opacity in ``[0, 1]``.
        colorbar : bool, str, or None, default False
            If truthy (or location string like ``'r'``), attach a colorbar
            synced with the terrain colormap and sea-level norm.
        colorbar_kw : dict of str to Any or None, optional
            Extra keyword arguments forwarded to ``self.colorbar()``.
        label : str or None, optional
            Optional series label.

        Returns
        -------
        Mappable
            Color-mapped handle usable with ``ax.colorbar(m)`` or
            ``fig.colorbar(m)``.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> x = np.linspace(-4.0, 4.0, 40)
        >>> y = np.linspace(-4.0, 4.0, 40)
        >>> X, Y = np.meshgrid(x, y)
        >>> Z = 1800.0 * np.exp(-0.22 * ((X - 0.6) ** 2 + (Y + 0.4) ** 2)) - 400.0
        >>> fig, ax = plt.subplots(proj="3d", refwidth=4.2, refheight=3.6)
        >>> m = ax.drape_terrain(X, Y, Z, cmap="topo_hypsometric", vert_exag=1.5, colorbar="r",
        ...                      colorbar_kw={"label": "Elevation ($z$, m)"})
        >>> ax.view_init(elev=30.0, azim=-50.0)
        >>> fig.save("drape_terrain_peak.svg")
        """
        from .norms import SeaLevelNorm
        from .terrain import _coerce_lights

        self._is_3d = True
        z_arr = np.ascontiguousarray(Z, dtype=np.float64)

        eff_az = float(azdeg)
        eff_alt = float(altdeg)
        eff_multi = bool(multidirectional)
        eff_lights = _coerce_lights(lights)
        hsv_min_val, hsv_max_val, hsv_min_sat, hsv_max_sat = 0.0, 1.0, 1.0, 0.0
        if lightsource is not None:
            eff_az = float(getattr(lightsource, "azdeg", eff_az))
            eff_alt = float(getattr(lightsource, "altdeg", eff_alt))
            eff_multi = bool(getattr(lightsource, "multidirectional", eff_multi))
            ls_lights = getattr(lightsource, "lights", None)
            eff_lights = _coerce_lights(ls_lights) if ls_lights is not None else None
            hsv_min_val = float(getattr(lightsource, "hsv_min_val", 0.0))
            hsv_max_val = float(getattr(lightsource, "hsv_max_val", 1.0))
            hsv_min_sat = float(getattr(lightsource, "hsv_min_sat", 1.0))
            hsv_max_sat = float(getattr(lightsource, "hsv_max_sat", 0.0))

        eff_cmap: str | None
        if cmap is None or (isinstance(cmap, str) and not cmap.strip()):
            eff_cmap = None
        else:
            eff_cmap = self._register_cmap(cmap)

        eff_norm = norm
        norm_spec = (
            getattr(eff_norm, "to_plotato_spec")()
            if eff_norm is not None and hasattr(eff_norm, "to_plotato_spec")
            else eff_norm
        )
        eff_vmin = vmin
        eff_vmax = vmax
        if eff_norm is not None:
            norm_vmin = getattr(eff_norm, "vmin", None)
            if eff_vmin is None and norm_vmin is not None:
                eff_vmin = float(norm_vmin)
            norm_vmax = getattr(eff_norm, "vmax", None)
            if eff_vmax is None and norm_vmax is not None:
                eff_vmax = float(norm_vmax)

        lo, hi = self._handle.add_drape_terrain(
            self._id,
            X,
            Y,
            z_arr,
            colormap=eff_cmap,
            vmin=eff_vmin,
            vmax=eff_vmax,
            color_norm=norm_spec,
            azdeg=eff_az,
            altdeg=eff_alt,
            multidirectional=eff_multi,
            lights=eff_lights,
            blend_mode=str(blend_mode),
            vert_exag=float(vert_exag),
            dx=float(dx) if dx is not None else None,
            dy=float(dy) if dy is not None else None,
            fraction=float(fraction),
            wireframe=bool(wireframe),
            alpha=float(alpha),
            label=label,
            hsv_min_val=hsv_min_val,
            hsv_max_val=hsv_max_val,
            hsv_min_sat=hsv_min_sat,
            hsv_max_sat=hsv_max_sat,
        )

        mappable_norm = eff_norm
        if (
            mappable_norm is None
            and eff_cmap is not None
            and eff_cmap.lower().rstrip("_rs")
            in {"topo_hypsometric", "swiss_relief", "ocean_bathy", "etopo_editorial"}
            and lo < 0.0
            and hi > 0.0
        ):
            mappable_norm = SeaLevelNorm(0.0, vmin=float(lo), vmax=float(hi))

        mappable = Mappable(
            eff_cmap if eff_cmap is not None else "Greys",
            float(lo),
            float(hi),
            self._id,
            norm=mappable_norm,
        )
        self._last_mappable = mappable
        self._maybe_add_guides(
            mappable,
            colorbar=colorbar,
            colorbar_kw=colorbar_kw,
        )
        return mappable

    def scatter3d(
        self,
        x: ArrayLike,
        y: ArrayLike,
        z: ArrayLike,
        *,
        s: SizeLike | None = None,
        c: ColorLike | ColorSequence | None = None,
        color: str | None = None,
        cmap: str | None = None,
        colormap: str | None = None,
        vmin: float | None = None,
        vmax: float | None = None,
        alpha: float = 1.0,
        label: str | None = None,
        marker: str | None = None,
    ) -> Mappable | Axes:
        r"""Plot 3D scatter markers in Cartesian ``(x, y, z)`` space.

        Projects and depth-sorts 3D points with optional per-point marker sizes
        ``s`` and scalar colormap encoding ``c`` through ``cmap``.

        Parameters
        ----------
        x : 1D array-like
            X-coordinates of the 3D points (length ``N``).
        y : 1D array-like
            Y-coordinates of the 3D points matching ``x``.
        z : 1D array-like
            Z-coordinates of the 3D points matching ``x``.
        s : float, 1D array-like, or None, optional
            Marker area(s) in points squared (scalar or per-point array).
        c : 1D array-like of float, str, or None, optional
            Per-point scalar values mapped through ``cmap``, or uniform color
            string.
        color : str or None, optional
            Uniform marker color when ``c`` is not color-mapped.
        cmap : str or None, optional
            Colormap name mapping numeric ``c`` values to marker colors.
        colormap : str or None, optional
            Long alias for ``cmap``.
        vmin : float or None, optional
            Lower normalization bound for numeric ``c``.
        vmax : float or None, optional
            Upper normalization bound for numeric ``c``.
        alpha : float, default 1.0
            Marker opacity in ``[0, 1]``.
        label : str or None, optional
            Legend label for the 3D scatter series.
        marker : str or None, optional
            Optional marker glyph symbol (accepted for Matplotlib 3D parity).

        Returns
        -------
        Mappable or Axes
            :class:`~plotato.axes.Mappable` when color-mapped via numeric ``c``,
            otherwise this :class:`~plotato.axes.Axes`.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> rng = np.random.default_rng(7)
        >>> t = np.linspace(0.0, 4.0 * np.pi, 80)
        >>> x = np.cos(t) + 0.08 * rng.normal(size=t.size)
        >>> y = np.sin(t) + 0.08 * rng.normal(size=t.size)
        >>> z = 0.25 * t
        >>> fig, ax = plt.subplots(proj="3d", refwidth=4.0, refheight=3.6)
        >>> ax.scatter3d(x, y, z, s=30.0, c=z, cmap="viridis")
        >>> ax.view_init(elev=24.0, azim=-40.0)
        >>> fig.save("scatter3d_helix.svg")
        """
        self._is_3d = True
        _ = marker
        c_values = None
        resolved_color = _coerce_single_color(color) if color is not None else None
        if c is not None:
            if isinstance(c, str):
                resolved_color = c
            elif (
                isinstance(c, (tuple, list))
                and len(c) in (3, 4)
                and all(isinstance(v, (int, float, np.number)) for v in c)
            ):
                resolved_color = _coerce_single_color(c)
            else:
                c_values = np.asarray(c, dtype=np.float64)

        mappable: Mappable | None = None
        if c_values is not None:
            mappable = self._record_mappable(c_values, cmap or colormap, vmin, vmax)
            use_cmap: str | None = mappable.colormap
            use_vmin = mappable.vmin
            use_vmax = mappable.vmax
        else:
            use_cmap = cmap or colormap
            use_vmin = vmin
            use_vmax = vmax

        self._handle.add_scatter3d(
            self._id,
            x,
            y,
            z,
            sizes=s,
            color=resolved_color,
            c_values=c_values,
            colormap=use_cmap,
            vmin=use_vmin,
            vmax=use_vmax,
            alpha=float(alpha),
            label=label,
        )
        return mappable if mappable is not None else cast("Axes", self)

    def plot3d(
        self,
        x: ArrayLike,
        y: ArrayLike,
        z: ArrayLike,
        *,
        color: str | None = None,
        c: str | None = None,
        linewidth: float | None = None,
        lw: float | None = None,
        linestyle: object = None,
        ls: object = None,
        dashes: object = None,
        alpha: float = 1.0,
        label: str | None = None,
    ) -> Axes:
        r"""Plot a 3D continuous polyline through ``(x, y, z)`` coordinates.

        Marks the axes as 3D and renders a projected curve in the 3D camera
        frame with configurable color, width, and opacity.

        Parameters
        ----------
        x : 1D array-like
            X-coordinates along the 3D curve (length ``N``).
        y : 1D array-like
            Y-coordinates along the 3D curve matching ``x``.
        z : 1D array-like
            Z-coordinates along the 3D curve matching ``x``.
        color : str or None, optional
            Line stroke color string.
        c : str or None, optional
            Short alias for ``color``.
        linewidth : float or None, optional
            Line stroke width in points.
        lw : float or None, optional
            Short alias for ``linewidth`` in points.
        linestyle : str, tuple, or None, optional
            Line dash style (``'-'``, ``'--'``, ``':'``, ``'-.'``, or dash tuple).
        ls : str, tuple, or None, optional
            Short alias for ``linestyle``.
        dashes : sequence of float or None, optional
            Custom dash pattern sequence in points.
        alpha : float, default 1.0
            Line opacity in ``[0, 1]``.
        label : str or None, optional
            Legend label for the 3D curve.

        Returns
        -------
        Axes
            This axes for chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> t = np.linspace(0.0, 6.0 * np.pi, 240)
        >>> x = np.cos(t) * (1.0 + 0.25 * np.cos(5.0 * t))
        >>> y = np.sin(t) * (1.0 + 0.25 * np.cos(5.0 * t))
        >>> z = 0.25 * np.sin(5.0 * t)
        >>> fig, ax = plt.subplots(proj="3d", refwidth=4.0, refheight=3.6)
        >>> ax.plot3d(x, y, z, color="#0f766e", linewidth=2.0, label="Torus knot")
        >>> ax.view_init(elev=26.0, azim=-35.0)
        >>> fig.save("plot3d_torus_knot.svg")
        """
        self._is_3d = True
        from ._axes_helpers import _normalize_linestyle_and_dashes

        eff_ls, eff_dp, eff_do = _normalize_linestyle_and_dashes(
            linestyle if linestyle is not None else ls, dashes=dashes
        )
        self._handle.add_line3d(
            self._id,
            x,
            y,
            z,
            color=color if color is not None else c,
            linewidth=linewidth if linewidth is not None else lw,
            alpha=float(alpha),
            label=label,
            linestyle=eff_ls,
            dash_pattern=eff_dp,
            dash_offset=eff_do,
        )
        return cast("Axes", self)

    line3d = plot3d

    def plot_trisurf(
        self,
        vertices: Any,
        indices: Any = None,
        *,
        z: ArrayLike | None = None,
        triangles: ArrayLike | None = None,
        vertex_colors: Any = None,
        color: str | None = None,
        face_color: str | None = None,
        alpha: float = 1.0,
        label: str | None = None,
    ) -> Axes:
        r"""Plot a 3D triangle mesh surface from vertices and triangle indices.

        Supports either ``plot_trisurf(vertices, indices)`` where ``vertices``
        has shape ``(N, 3)`` and ``indices`` has shape ``(T, 3)``, or
        ``plot_trisurf(x, y, z=z, triangles=tris)`` with separate 1D coordinate
        arrays.

        Parameters
        ----------
        vertices : 2D array-like of shape ``(N, 3)`` or 1D x-array
            Either an ``(N, 3)`` array of ``(x, y, z)`` vertex coordinates, or
            a 1D array of x-coordinates when ``z`` is supplied.
        indices : 2D array-like of int of shape ``(T, 3)`` or 1D y-array, optional
            Triangle vertex index triplets when ``vertices`` is ``(N, 3)``, or
            a 1D array of y-coordinates when ``z`` is provided.
        z : 1D array-like or None, optional
            1D z-coordinates pairing with 1D ``vertices`` (x) and ``indices`` (y).
        triangles : 2D array-like of int of shape ``(T, 3)`` or None, optional
            Explicit triangle vertex index triplets when passing ``x, y, z``.
        vertex_colors : 2D array-like of shape ``(N, 3|4)`` or None, optional
            Optional per-vertex RGB/RGBA float colors in ``[0, 1]``.
        color : str or None, optional
            Uniform face color string when ``vertex_colors`` is not provided.
        face_color : str or None, optional
            Alias for ``color`` specifying the uniform mesh face color.
        alpha : float, default 1.0
            Surface opacity in ``[0, 1]``.
        label : str or None, optional
            Optional legend label for the 3D triangle mesh.

        Returns
        -------
        Axes
            This axes for chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> verts = np.array([
        ...     [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0],
        ...     [0.0, -1.0, 0.0], [0.0, 0.0, 1.2],
        ... ])
        >>> tris = np.array([[4, 0, 1], [4, 1, 2], [4, 2, 3], [4, 3, 0]])
        >>> fig, ax = plt.subplots(proj="3d", refwidth=3.8, refheight=3.4)
        >>> ax.plot_trisurf(verts, tris, color="#0f766e", alpha=0.88)
        >>> ax.view_init(elev=25.0, azim=-40.0)
        >>> fig.save("plot_trisurf_pyramid.svg")
        """
        self._is_3d = True
        if z is not None and triangles is not None:
            x_arr = np.asarray(vertices, dtype=np.float64)
            y_arr = np.asarray(indices, dtype=np.float64)
            z_arr = np.asarray(z, dtype=np.float64)
            verts = np.column_stack([x_arr, y_arr, z_arr])
            tris = triangles
        else:
            verts = vertices
            tris = triangles if triangles is not None else indices
            if tris is None:
                raise ValueError("plot_trisurf/mesh3d requires triangle indices")

        self._handle.add_mesh3d(
            self._id,
            verts,
            tris,
            vertex_colors=vertex_colors,
            face_color=face_color if face_color is not None else color,
            alpha=float(alpha),
            label=label,
        )
        return cast("Axes", self)

    mesh3d = plot_trisurf

    def bar3d(
        self,
        x: ArrayLike,
        y: ArrayLike,
        z: ArrayLike,
        dx: object,
        dy: object,
        dz: object,
        **kwargs: Any,
    ) -> object:
        r"""Render 3D rectangular prism bars using the native 3D mesh Z-buffer.

        Convenience method delegating to :func:`plotato.plot3d.bar3d`.

        Parameters
        ----------
        x : 1D array-like
            Base corner x-coordinates for each 3D bar.
        y : 1D array-like
            Base corner y-coordinates matching ``x``.
        z : float or 1D array-like
            Base z-elevation(s) from which each 3D bar rises.
        dx : float or 1D array-like
            Scalar or per-bar width(s) along the x-axis matching ``x`` and ``y``.
        dy : float or 1D array-like
            Scalar or per-bar depth(s) along the y-axis matching ``x`` and ``y``.
        dz : 1D array-like
            Bar height(s) along the z-axis matching ``x`` and ``y``.
        **kwargs : Any
            Additional styling options forwarded to
            :func:`plotato.plot3d.bar3d`, including ``color``, ``cmap``,
            ``shade``, ``alpha``, and ``label``.

        Returns
        -------
        Axes or Mappable
            Handle returned by :func:`plotato.plot3d.bar3d`.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> gx, gy = np.meshgrid(np.arange(4, dtype=float), np.arange(4, dtype=float))
        >>> x, y = gx.ravel(), gy.ravel()
        >>> dz = 1.0 + 0.6 * x + 0.4 * y
        >>> fig, ax = plt.subplots(proj="3d", refwidth=4.0, refheight=3.6)
        >>> ax.bar3d(x, y, np.zeros_like(dz), 0.7, 0.7, dz, cmap="viridis")
        >>> ax.view_init(elev=28.0, azim=-45.0)
        >>> fig.save("ax_bar3d_grid.svg")
        """
        from . import plot3d as _plot3d

        if TYPE_CHECKING:
            self = cast("Axes", self)
        return _plot3d.bar3d(self, x, y, z, dx, dy, dz, **kwargs)

    def quiver3d(
        self,
        X: ArrayLike,
        Y: ArrayLike,
        Z: ArrayLike,
        U: object,
        V: object,
        W: object,
        **kwargs: Any,
    ) -> object:
        r"""Render 3D vector arrows with shafts and arrowheads in ``(X, Y, Z)`` space.

        Convenience method delegating to :func:`plotato.plot3d.quiver3d`.

        Parameters
        ----------
        X : array-like
            Arrow tail x-coordinates (1D or 3D grid).
        Y : array-like
            Arrow tail y-coordinates matching ``X``.
        Z : array-like
            Arrow tail z-coordinates matching ``X``.
        U : array-like
            X-component of each 3D vector matching ``X``.
        V : array-like
            Y-component of each 3D vector matching ``X``.
        W : array-like
            Z-component of each 3D vector matching ``X``.
        **kwargs : Any
            Options forwarded to :func:`plotato.plot3d.quiver3d`, including
            ``length``, ``normalize``, ``arrow_length_ratio``, ``color``,
            ``cmap``, ``linewidth``, and ``alpha``.

        Returns
        -------
        Axes or Mappable
            Handle returned by :func:`plotato.plot3d.quiver3d`.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> g = np.linspace(-1.0, 1.0, 3)
        >>> X, Y, Z = np.meshgrid(g, g, g)
        >>> U, V, W = -Y, X, 0.4 * np.ones_like(Z)
        >>> fig, ax = plt.subplots(proj="3d", refwidth=4.0, refheight=3.6)
        >>> ax.quiver3d(X, Y, Z, U, V, W, length=0.45, normalize=True, color="#1d4ed8")
        >>> ax.view_init(elev=24.0, azim=-40.0)
        >>> fig.save("ax_quiver3d_curl.svg")
        """
        from . import plot3d as _plot3d

        if TYPE_CHECKING:
            self = cast("Axes", self)
        return _plot3d.quiver3d(self, X, Y, Z, U, V, W, **kwargs)

    def contour3d(
        self,
        X: ArrayLike,
        Y: ArrayLike,
        Z: ArrayLike,
        **kwargs: Any,
    ) -> object:
        r"""Render 3D contour isolines with optional wall projection via ``zdir``/``offset``.

        Convenience method delegating to :func:`plotato.plot3d.contour3d`.

        Parameters
        ----------
        X : 1D or 2D array-like
            Horizontal grid x-coordinates matching ``Z.shape``.
        Y : 1D or 2D array-like
            Horizontal grid y-coordinates matching ``Z.shape``.
        Z : 2D array-like
            2D scalar height/field matrix of shape ``(nrows, ncols)``.
        **kwargs : Any
            Options forwarded to :func:`plotato.plot3d.contour3d`, including
            ``levels``, ``zdir``, ``offset``, ``cmap``, ``color``,
            ``linewidth``, and ``alpha``.

        Returns
        -------
        Mappable or Axes
            Handle returned by :func:`plotato.plot3d.contour3d`.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> x = np.linspace(-2.5, 2.5, 32)
        >>> y = np.linspace(-2.5, 2.5, 32)
        >>> X, Y = np.meshgrid(x, y)
        >>> Z = np.exp(-0.35 * (X ** 2 + Y ** 2))
        >>> fig, ax = plt.subplots(proj="3d", refwidth=4.0, refheight=3.6)
        >>> ax.contour3d(X, Y, Z, levels=8, cmap="viridis")
        >>> ax.view_init(elev=28.0, azim=-45.0)
        >>> fig.save("ax_contour3d_hill.svg")
        """
        from . import plot3d as _plot3d

        if TYPE_CHECKING:
            self = cast("Axes", self)
        return _plot3d.contour3d(self, X, Y, Z, **kwargs)

    def voxels(
        self,
        filled: object,
        **kwargs: Any,
    ) -> object:
        r"""Render exposed exterior faces of a 3D boolean voxel occupancy grid.

        Convenience method delegating to :func:`plotato.plot3d.voxels`.

        Parameters
        ----------
        filled : 3D array-like of bool
            Boolean occupancy array of shape ``(nx, ny, nz)`` where ``True``
            marks occupied voxel cells.
        **kwargs : Any
            Options forwarded to :func:`plotato.plot3d.voxels`, including
            ``facecolors``, ``edgecolor``, ``alpha``, and ``shade``.

        Returns
        -------
        Axes
            Handle returned by :func:`plotato.plot3d.voxels`.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> ix, iy, iz = np.indices((5, 5, 5))
        >>> filled = ((ix - 2) ** 2 + (iy - 2) ** 2 + (iz - 2) ** 2) <= 4
        >>> fig, ax = plt.subplots(proj="3d", refwidth=3.8, refheight=3.6)
        >>> ax.voxels(filled, facecolors="#0f766e", alpha=0.88)
        >>> ax.view_init(elev=25.0, azim=-40.0)
        >>> fig.save("ax_voxels_sphere.svg")
        """
        from . import plot3d as _plot3d

        if TYPE_CHECKING:
            self = cast("Axes", self)
        return _plot3d.voxels(self, filled, **kwargs)

    def view_init(
        self,
        elev: float | None = None,
        azim: float | None = None,
        *,
        distance: float | None = None,
        fov: float | None = None,
        orthographic: bool | None = None,
    ) -> Axes:
        r"""Configure the 3D camera elevation, azimuth, distance, FOV, and projection mode.

        Updates the active 3D perspective or orthographic camera parameters for
        this axes.

        Parameters
        ----------
        elev : float or None, optional
            Camera elevation angle above the x-y plane in degrees (e.g. ``25.0``).
        azim : float or None, optional
            Camera azimuth angle around the z-axis in degrees (e.g. ``-45.0``).
        distance : float or None, optional
            Camera distance from the scene center in normalized scene units.
        fov : float or None, optional
            Vertical field of view in degrees for perspective projection.
        orthographic : bool or None, optional
            If ``True``, switch to orthographic projection; if ``False``, use
            perspective projection.

        Returns
        -------
        Axes
            This axes for chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> t = np.linspace(0.0, 4.0 * np.pi, 120)
        >>> fig, ax = plt.subplots(proj="3d", refwidth=3.8, refheight=3.4)
        >>> ax.plot3d(np.cos(t), np.sin(t), 0.2 * t, color="#1d4ed8", linewidth=2.0)
        >>> ax.view_init(elev=32.0, azim=-60.0, fov=35.0, orthographic=False)
        >>> fig.save("ax_view_init_camera.svg")
        """
        self._is_3d = True
        self._handle.set_camera3d(
            self._id,
            elev=elev,
            azim=azim,
            distance=distance,
            fov=fov,
            orthographic=orthographic,
        )
        return cast("Axes", self)
