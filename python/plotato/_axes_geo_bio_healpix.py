"""HEALPix and unstructured geographic mesh methods for Plotato Axes."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any
from ._typing import ArrayLike, ColorLike, ColorSequence, ColormapLike, GuidePlacement
import numpy as np
from ._axes_helpers import Mappable, _coerce_single_color

if TYPE_CHECKING:
    pass


if TYPE_CHECKING:
    from ._typing_protocols import _AxesMixinHost as _MixinBase
else:
    _MixinBase = object


class _AxesGeoBioHealpixMixin(_MixinBase):
    """HEALPix and unstructured geographic mesh methods for Plotato Axes."""

    def healpix(
        self,
        values: ArrayLike,
        *,
        nest: bool = False,
        ordering: str | None = None,
        rasterize: bool = True,
        out_shape: tuple[int, int] = (256, 512),
        boundary_step: int = 2,
        nodata: float | None = None,
        cmap: ColormapLike | None = None,
        vmin: float | None = None,
        vmax: float | None = None,
        alpha: float = 1.0,
        edgecolor: ColorLike | ColorSequence | None = None,
        edgecolors: ColorLike | ColorSequence | None = None,
        ec: ColorLike | ColorSequence | None = None,
        linewidth: float | None = None,
        linewidths: float | None = None,
        lw: float | None = None,
        colorbar: GuidePlacement = False,
        colorbar_kw: dict[str, object] | None = None,
        label: str | None = None,
        zorder: int | None = None,
        **kwargs: object,
    ) -> Mappable:
        """Render a native pure-Rust HEALPix spherical pixel map (RING or NESTED ordering).

        Projects a 1D HEALPix map of length ``12 * nside**2`` (power-of-two ``nside``) onto
        any of Plotato's 51 built-in geographic projections using either fast direct pixel
        rasterization (``rasterize=True``) or exact spherical diamond polygon boundaries
        (``rasterize=False``).

        Parameters
        ----------
        values : 1D array-like
            HEALPix map values of length ``12 * nside**2``.
        nest : bool, default False
            If True, interpret pixel indices in NESTED ordering; otherwise RING ordering.
        ordering : {"ring", "nested", "nest"}, optional
            Explicit ordering name overriding ``nest`` when provided.
        rasterize : bool, default True
            When True, rasterize directly via O(1) per-pixel inverse projection (fast even
            for high ``nside``). When False, project each pixel's spherical diamond boundary.
        out_shape : tuple of (int, int), default (256, 512)
            Output raster dimensions ``(out_rows, out_cols)`` when ``rasterize=True``.
        boundary_step : int, default 2
            Subdivision segments per diamond edge when ``rasterize=False``.
        nodata : float, optional
            Sentinel nodata value masked alongside ``NaN``/``Inf``.
        cmap : str or Colormap, optional
            Colormap applied to scalar pixel values.
        vmin, vmax : float, optional
            Explicit colormap normalization bounds.
        alpha : float, default 1.0
            Opacity in ``[0, 1]``.
        edgecolor, edgecolors, ec : color-like, optional
            Cell outline color when ``rasterize=False``.
        linewidth, linewidths, lw : float, optional
            Cell outline width in points when ``rasterize=False``.
        colorbar : bool or str, default False
            If truthy, attach a colorbar (or place at the specified side string).
        colorbar_kw : dict, optional
            Extra keyword arguments forwarded to ``ax.colorbar(...)``.
        label : str, optional
            Optional series label.
        zorder : int, optional
            Drawing layer order.

        Returns
        -------
        Mappable
            Color-mapped handle usable with ``ax.colorbar(m)`` or ``fig.colorbar(m)``.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> rng = np.random.default_rng(42)
        >>> nside = 8
        >>> hpx_values = np.sin(np.linspace(0.0, 6.0 * np.pi, 12 * nside * nside)) + 0.1 * rng.normal(size=12 * nside * nside)
        >>> fig, ax = plt.subplots(proj="moll", refwidth=4.4)
        >>> m = ax.healpix(hpx_values, nest=False, cmap="Plasma", out_shape=(64, 128), colorbar="b", label="Intensity ($I$)")
        >>> assert "<svg" in fig.to_svg()
        """
        eff_nest = bool(nest)
        if ordering is not None:
            ord_norm = str(ordering).strip().lower()
            if ord_norm in ("nested", "nest"):
                eff_nest = True
            elif ord_norm == "ring":
                eff_nest = False
            else:
                raise ValueError(
                    f"healpix ordering must be 'ring' or 'nested', got {ordering!r}"
                )

        vals_arr = np.ascontiguousarray(np.asarray(values, dtype=np.float64).ravel())
        vals_for_style = vals_arr
        eff_nodata = float(nodata) if nodata is not None else None
        if eff_nodata is not None and np.isfinite(eff_nodata):
            tol = 1e-12 * max(abs(eff_nodata), 1.0)
            vals_for_style = np.where(
                np.abs(vals_arr - eff_nodata) <= tol, np.nan, vals_arr
            )

        mappable = self._resolve_2d_style(
            vals_for_style,
            cmap=cmap,
            colormap=kwargs.pop("colormap", None),
            colors=kwargs.pop("colors", None),
            cmap_kw=kwargs.pop("cmap_kw", None),
            sequential=bool(kwargs.pop("sequential", False)),
            cyclic=bool(kwargs.pop("cyclic", False)),
            diverging=kwargs.pop("diverging", None),
            qualitative=bool(kwargs.pop("qualitative", False)),
            norm=kwargs.pop("norm", None),
            norm_kw=kwargs.pop("norm_kw", None),
            levels=kwargs.pop("levels", None),
            values_centers=kwargs.pop("values_centers", None),
            discrete=kwargs.pop("discrete", None),
            vmin=vmin,
            vmax=vmax,
            vcenter=kwargs.pop("vcenter", None),
            robust=kwargs.pop("robust", None),
            symmetric=bool(kwargs.pop("symmetric", False)),
            positive=bool(kwargs.pop("positive", False)),
            negative=bool(kwargs.pop("negative", False)),
            nozero=bool(kwargs.pop("nozero", False)),
            extend=kwargs.pop("extend", None),
            default_discrete=False,
        )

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
        resolved_lw = float(raw_lw) if raw_lw is not None else None
        out_rows, out_cols = int(out_shape[0]), int(out_shape[1])

        lo, hi = self._handle.add_healpix(
            self._id,
            vals_arr,
            nest=eff_nest,
            colormap=mappable.colormap,
            vmin=mappable.vmin,
            vmax=mappable.vmax,
            rasterize=bool(rasterize),
            out_rows=out_rows,
            out_cols=out_cols,
            boundary_step=max(1, int(boundary_step)),
            nodata=eff_nodata,
            alpha=float(alpha),
            edgecolor=resolved_ec,
            linewidth=resolved_lw,
            label=label,
            zorder=int(zorder) if zorder is not None else None,
        )
        mappable.vmin = float(lo)
        mappable.vmax = float(hi)
        self._last_mappable = mappable
        self.collections.append(mappable)
        self._maybe_add_guides(
            mappable,
            colorbar=colorbar,
            colorbar_kw=colorbar_kw,
        )
        return mappable

    def geo_mesh(
        self,
        cell_vertices: Any,
        values: ArrayLike | None = None,
        *,
        mesh_type: str | None = None,
        triangles: ArrayLike | None = None,
        nest: bool = False,
        ordering: str | None = None,
        rasterize: bool = True,
        out_shape: tuple[int, int] = (256, 512),
        boundary_step: int = 2,
        nodata: float | None = None,
        cmap: ColormapLike | None = None,
        vmin: float | None = None,
        vmax: float | None = None,
        alpha: float = 1.0,
        edgecolor: ColorLike | ColorSequence | None = None,
        edgecolors: ColorLike | ColorSequence | None = None,
        ec: ColorLike | ColorSequence | None = None,
        linewidth: float | None = None,
        linewidths: float | None = None,
        lw: float | None = None,
        colorbar: GuidePlacement = False,
        colorbar_kw: dict[str, object] | None = None,
        label: str | None = None,
        zorder: int | None = None,
        **kwargs: object,
    ) -> Mappable:
        """Render an unstructured spherical polygon or cell mesh on geographic axes.

        Supports MPAS/Voronoi polygonal meshes, ICON/triangular meshes (per-face or
        per-vertex values), H3 hexagonal grids, and HEALPix maps in pure Rust with
        automatic antimeridian splitting, orthographic horizon clipping, and
        degenerate-cell filtering across SVG, PDF, PNG, and WGPU backends.

        Parameters
        ----------
        cell_vertices : sequence, ndarray, or tuple
            Unstructured cell geometry in any of these formats:
            - Ragged sequence of cell polygon rings ``[[(lon, lat), ...], ...]``
              (MPAS/Voronoi pentagons/hexagons, H3 hexagons, arbitrary polygons).
            - 3D array of shape ``(n_cells, max_verts, 2)`` (NaN-padded or fixed-N,
              e.g. ``(N, 3, 2)`` ICON triangles or ``(N, 6, 2)`` H3 hexagons).
            - Flat CSR 3-tuple ``(lons, lats, cell_offsets)`` for zero-overhead meshes.
            - Triangular mesh tuple ``(lons, lats, triangles)`` (or pass ``triangles=``
              with ``cell_vertices=(lons, lats)``) for ``mesh_type="tri_mesh"`` / ``"icon"``.
            - 1D HEALPix pixel array when ``mesh_type="healpix"`` and ``values`` is None.
            - Sequence of H3 index strings when ``mesh_type="h3_hex"`` (requires ``h3``).
        values : 1D array-like, optional
            Per-cell scalar values (or per-vertex values for triangular meshes).
            Non-finite (``NaN``) cells are skipped cleanly.
        mesh_type : {"voronoi", "mpas", "tri_mesh", "icon", "h3_hex", "healpix"}, optional
            Optional explicit mesh family hint.
        triangles : 2D integer array-like of shape (n_tris, 3), optional
            Triangle vertex indices when passing ``cell_vertices=(lons, lats)``.
        nest : bool, default False
            HEALPix NESTED ordering flag when ``mesh_type="healpix"``.
        ordering : {"ring", "nested"}, optional
            Explicit HEALPix ordering when ``mesh_type="healpix"``.
        rasterize : bool, default True
            HEALPix rasterization mode when ``mesh_type="healpix"``.
        out_shape : tuple of (int, int), default (256, 512)
            HEALPix output raster resolution when ``mesh_type="healpix"``.
        boundary_step : int, default 2
            HEALPix polygon edge subdivision when ``rasterize=False``.
        nodata : float, optional
            Sentinel nodata value masked alongside ``NaN``/``Inf``.
        cmap : str or Colormap, optional
            Colormap name or ``Colormap`` instance mapping per-cell or
            per-vertex scalar values to polygon fill colors.
        vmin, vmax : float, optional
            Explicit colormap normalization bounds.
        alpha : float, default 1.0
            Cell fill opacity in ``[0, 1]``.
        edgecolor, edgecolors, ec : str, tuple, or None, optional
            Optional cell outline stroke color specification (CSS/hex name or
            RGB/RGBA tuple) drawn around each projected mesh polygon.
        linewidth, linewidths, lw : float, optional
            Optional cell outline stroke width in points.
        colorbar : bool or str, default False
            If truthy, attach a colorbar (or place at the specified side string).
        colorbar_kw : dict, optional
            Extra keyword arguments forwarded to ``ax.colorbar(...)``.
        label : str, optional
            Optional series label.
        zorder : int, optional
            Drawing layer order.

        Returns
        -------
        Mappable
            Color-mapped handle usable with ``ax.colorbar(m)`` or ``fig.colorbar(m)``.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> cells = [
        ...     [(-30.0, 10.0), (0.0, 10.0), (0.0, 35.0), (-30.0, 35.0)],
        ...     [(0.0, 10.0), (30.0, 10.0), (30.0, 35.0), (0.0, 35.0)],
        ...     [(-15.0, 35.0), (15.0, 35.0), (15.0, 58.0), (-15.0, 58.0)],
        ... ]
        >>> vals = np.array([14.2, 21.8, 9.5])
        >>> fig, ax = plt.subplots(proj="robinson", refwidth=4.4)
        >>> m = ax.geo_mesh(cells, vals, cmap="Viridis", edgecolor="white", lw=0.6)
        >>> ax.colorbar(m, loc="b", label="Flux ($F$)")
        >>> assert "<svg" in fig.to_svg()
        """
        mt = str(mesh_type).strip().lower() if mesh_type is not None else ""
        if mt in ("healpix", "hpx"):
            hpx_vals = values if values is not None else cell_vertices
            return self.healpix(
                hpx_vals,
                nest=nest,
                ordering=ordering,
                rasterize=rasterize,
                out_shape=out_shape,
                boundary_step=boundary_step,
                nodata=nodata,
                cmap=cmap,
                vmin=vmin,
                vmax=vmax,
                alpha=alpha,
                edgecolor=edgecolor,
                edgecolors=edgecolors,
                ec=ec,
                linewidth=linewidth,
                linewidths=linewidths,
                lw=lw,
                colorbar=colorbar,
                colorbar_kw=colorbar_kw,
                label=label,
                zorder=zorder,
                **kwargs,
            )

        if values is None:
            raise ValueError(
                "geo_mesh() requires `values` for polygonal/triangular meshes"
            )

        vals_arr = np.ascontiguousarray(np.asarray(values, dtype=np.float64).ravel())
        eff_nodata = float(nodata) if nodata is not None else None
        if eff_nodata is not None and np.isfinite(eff_nodata):
            tol = 1e-12 * max(abs(eff_nodata), 1.0)
            vals_arr = np.where(np.abs(vals_arr - eff_nodata) <= tol, np.nan, vals_arr)

        mappable = self._resolve_2d_style(
            vals_arr,
            cmap=cmap,
            colormap=kwargs.pop("colormap", None),
            colors=kwargs.pop("colors", None),
            cmap_kw=kwargs.pop("cmap_kw", None),
            sequential=bool(kwargs.pop("sequential", False)),
            cyclic=bool(kwargs.pop("cyclic", False)),
            diverging=kwargs.pop("diverging", None),
            qualitative=bool(kwargs.pop("qualitative", False)),
            norm=kwargs.pop("norm", None),
            norm_kw=kwargs.pop("norm_kw", None),
            levels=kwargs.pop("levels", None),
            values_centers=kwargs.pop("values_centers", None),
            discrete=kwargs.pop("discrete", None),
            vmin=vmin,
            vmax=vmax,
            vcenter=kwargs.pop("vcenter", None),
            robust=kwargs.pop("robust", None),
            symmetric=bool(kwargs.pop("symmetric", False)),
            positive=bool(kwargs.pop("positive", False)),
            negative=bool(kwargs.pop("negative", False)),
            nozero=bool(kwargs.pop("nozero", False)),
            extend=kwargs.pop("extend", None),
            default_discrete=False,
        )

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
        resolved_lw = float(raw_lw) if raw_lw is not None else None
        eff_zorder = int(zorder) if zorder is not None else None

        # 1. Triangular spherical mesh path (ICON / tri_mesh)
        is_tri_tuple = (
            isinstance(cell_vertices, tuple)
            and len(cell_vertices) == 3
            and np.asarray(cell_vertices[2]).ndim == 2
            and np.asarray(cell_vertices[2]).shape[1] == 3
        )
        if triangles is not None or is_tri_tuple:
            if is_tri_tuple:
                t_lons = np.ascontiguousarray(
                    np.asarray(cell_vertices[0], dtype=np.float64).ravel()
                )
                t_lats = np.ascontiguousarray(
                    np.asarray(cell_vertices[1], dtype=np.float64).ravel()
                )
                t_tris = np.ascontiguousarray(
                    np.asarray(cell_vertices[2], dtype=np.int64)
                )
            else:
                if (
                    not isinstance(cell_vertices, (tuple, list))
                    or len(cell_vertices) != 2
                ):
                    raise ValueError(
                        "geo_mesh() with triangles= expects cell_vertices=(lons, lats)"
                    )
                t_lons = np.ascontiguousarray(
                    np.asarray(cell_vertices[0], dtype=np.float64).ravel()
                )
                t_lats = np.ascontiguousarray(
                    np.asarray(cell_vertices[1], dtype=np.float64).ravel()
                )
                t_tris = np.ascontiguousarray(np.asarray(triangles, dtype=np.int64))
            lo, hi = self._handle.add_geo_trimesh(
                self._id,
                t_lons,
                t_lats,
                t_tris,
                vals_arr,
                colormap=mappable.colormap,
                vmin=mappable.vmin,
                vmax=mappable.vmax,
                alpha=float(alpha),
                edgecolor=resolved_ec,
                linewidth=resolved_lw,
                label=label,
                zorder=eff_zorder,
            )
            mappable.vmin = float(lo)
            mappable.vmax = float(hi)
            self._last_mappable = mappable
            self.collections.append(mappable)
            self._maybe_add_guides(
                mappable,
                colorbar=colorbar,
                colorbar_kw=colorbar_kw,
            )
            return mappable

        # 2. Optional H3 index strings (when user passes H3 cell IDs with `h3` installed)
        if (
            mt in ("h3", "h3_hex")
            and isinstance(cell_vertices, Sequence)
            and not isinstance(cell_vertices, (str, bytes))
            and len(cell_vertices) > 0
            and isinstance(cell_vertices[0], str)
        ):
            try:
                import h3 as _h3  # type: ignore[import-not-found]
            except ImportError as exc:
                raise ImportError(
                    "Passing H3 index strings to geo_mesh(mesh_type='h3_hex') requires the "
                    "optional `h3` package, or pass precomputed hex vertices `(n_cells, 6, 2)`."
                ) from exc
            boundary_fn = getattr(_h3, "cell_to_boundary", None) or getattr(
                _h3, "h3_to_geo_boundary", None
            )
            if boundary_fn is None:
                raise RuntimeError("Installed `h3` package lacks cell_to_boundary")
            cell_vertices = [
                [(float(lon), float(lat)) for lat, lon in boundary_fn(cid)]
                for cid in cell_vertices
            ]

        # 3. Direct flat CSR tuple: (lons, lats, cell_offsets)
        if (
            isinstance(cell_vertices, tuple)
            and len(cell_vertices) == 3
            and np.asarray(cell_vertices[2]).ndim == 1
        ):
            csr_lons = np.ascontiguousarray(
                np.asarray(cell_vertices[0], dtype=np.float64).ravel()
            )
            csr_lats = np.ascontiguousarray(
                np.asarray(cell_vertices[1], dtype=np.float64).ravel()
            )
            csr_offsets = [int(v) for v in np.asarray(cell_vertices[2]).ravel()]
        else:
            # 4. 3D array (n_cells, max_verts, 2) or ragged list of polygon rings
            flat_lons: list[float] = []
            flat_lats: list[float] = []
            csr_offsets = [0]
            if isinstance(cell_vertices, np.ndarray) and cell_vertices.ndim == 3:
                if cell_vertices.shape[2] != 2:
                    raise ValueError(
                        f"3D cell_vertices must have shape (n_cells, max_verts, 2), got {cell_vertices.shape}"
                    )
                arr3 = np.asarray(cell_vertices, dtype=np.float64)
                n_cells, max_v, _ = arr3.shape
                for ci in range(n_cells):
                    ring = arr3[ci]
                    valid = np.isfinite(ring[:, 0]) & np.isfinite(ring[:, 1])
                    if np.all(valid):
                        flat_lons.extend(ring[:, 0].tolist())
                        flat_lats.extend(ring[:, 1].tolist())
                    else:
                        valid_pts = ring[valid]
                        flat_lons.extend(valid_pts[:, 0].tolist())
                        flat_lats.extend(valid_pts[:, 1].tolist())
                    csr_offsets.append(len(flat_lons))
            else:
                for ring_raw in cell_vertices:
                    ring_arr = np.asarray(ring_raw, dtype=np.float64)
                    if ring_arr.ndim != 2 or ring_arr.shape[1] < 2:
                        raise ValueError(
                            f"Each cell ring must have shape (n_verts, 2), got {ring_arr.shape}"
                        )
                    valid = np.isfinite(ring_arr[:, 0]) & np.isfinite(ring_arr[:, 1])
                    pts = ring_arr[valid]
                    flat_lons.extend(pts[:, 0].tolist())
                    flat_lats.extend(pts[:, 1].tolist())
                    csr_offsets.append(len(flat_lons))
            csr_lons = np.asarray(flat_lons, dtype=np.float64)
            csr_lats = np.asarray(flat_lats, dtype=np.float64)

        lo, hi = self._handle.add_geo_mesh(
            self._id,
            csr_lons,
            csr_lats,
            csr_offsets,
            vals_arr,
            colormap=mappable.colormap,
            vmin=mappable.vmin,
            vmax=mappable.vmax,
            alpha=float(alpha),
            edgecolor=resolved_ec,
            linewidth=resolved_lw,
            label=label,
            zorder=eff_zorder,
        )
        mappable.vmin = float(lo)
        mappable.vmax = float(hi)
        self._last_mappable = mappable
        self.collections.append(mappable)
        self._maybe_add_guides(
            mappable,
            colorbar=colorbar,
            colorbar_kw=colorbar_kw,
        )
        return mappable
