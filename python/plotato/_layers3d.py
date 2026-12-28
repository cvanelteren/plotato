"""Unified v0.8.0 3D layer and multidimensional image-cube methods for Plotato Axes.

All five public methods (`mesh`, `points3d`, `volume`, `isosurface`, `image_cube`)
lower large NumPy arrays through the binary-buffer `add_layer` PyO3 entrypoint with
zero JSON array serialization, while keeping legacy `mesh3d`, `plot_trisurf`,
`scatter3d`, and `voxels` unchanged.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any
from ._typing import ArrayLike, ColorLike, ColorSequence, ColormapLike, NormLike

import numpy as np

from ._axes_helpers import Mappable, _unwrap_plotato_spec
from .colors import Colormap, parse_color_rgba
from .rc import rc

_VALID_SHADING = frozenset({"smooth", "flat", "unlit"})
_VALID_VOLUME_MODES = frozenset({"mip", "alpha", "shaded"})
_VALID_SLICE_AXES = frozenset({"x", "y", "z"})
_VALID_INTERP = frozenset({"nearest", "bilinear", "linear", "none"})


def _as_c_f32(
    arr: ArrayLike, name: str, *, expected_ndim: int | tuple[int, ...]
) -> np.ndarray:
    """Validate shape and return a C-contiguous little-endian float32 array without copying when already contiguous."""
    a = np.asarray(arr)
    allowed = (expected_ndim,) if isinstance(expected_ndim, int) else expected_ndim
    if a.ndim not in allowed:
        raise ValueError(f"{name} must have ndim in {allowed}, got shape {a.shape}")
    if a.size == 0:
        raise ValueError(f"{name} must be non-empty")
    return np.ascontiguousarray(a, dtype=np.dtype("<f4"))


def _as_c_u32(arr: ArrayLike, name: str, *, expected_ndim: int) -> np.ndarray:
    """Validate integer dtype/shape and return a C-contiguous little-endian uint32 array."""
    a = np.asarray(arr)
    if a.ndim != expected_ndim:
        raise ValueError(f"{name} must have ndim={expected_ndim}, got shape {a.shape}")
    if a.size == 0:
        raise ValueError(f"{name} must be non-empty")
    if np.issubdtype(a.dtype, np.floating):
        raise ValueError(f"{name} must have an integer dtype, got {a.dtype}")
    if np.any(a < 0):
        raise ValueError(f"{name} must contain non-negative vertex indices")
    return np.ascontiguousarray(a, dtype=np.dtype("<u4"))


def _serialize_color_norm(norm: object) -> object:
    """Convert a string, Plotato Norm object, or dict into a Plotato `ColorNorm` JSON value."""
    if norm is None:
        return "Linear"
    if isinstance(norm, str):
        key = norm.strip().lower()
        if key in ("linear", "lin"):
            return "Linear"
        if key == "log":
            return "Log"
        raise ValueError(
            f"unsupported string norm {norm!r}; expected 'linear' or 'log'"
        )
    if isinstance(norm, Mapping):
        return dict(norm)
    unwrapped = _unwrap_plotato_spec(norm)
    if isinstance(unwrapped, (str, dict)):
        return unwrapped
    raise ValueError(f"unsupported norm specification: {norm!r}")


def _resolve_cmap_name(cmap: ColormapLike | None) -> str:
    """Resolve a Colormap instance or colormap name string to its Plotato name."""
    if cmap is None:
        return str(rc["cmap"])
    if isinstance(cmap, Colormap):
        return cmap.to_plotato_name()
    return str(cmap)


def _build_scalar_map(
    cmap: ColormapLike | None,
    norm: NormLike | object | None,
    vmin: float | None,
    vmax: float | None,
) -> dict[str, Any]:
    """Construct a serialized `ScalarMap` JSON dictionary."""
    out: dict[str, object] = {
        "colormap": _resolve_cmap_name(cmap),
        "norm": _serialize_color_norm(norm),
    }
    if vmin is not None:
        out["vmin"] = float(vmin)
    if vmax is not None:
        out["vmax"] = float(vmax)
    return out


def _rgba_dict(color: ColorLike | ColorSequence) -> dict[str, float]:
    """Parse any CSS/hex/tuple color into Plotato's `{r, g, b, a}` JSON object."""
    r, g, b, a = parse_color_rgba(color)
    return {"r": float(r), "g": float(g), "b": float(b), "a": float(a)}


def _encode_layer_color(
    color: ColorLike | ColorSequence | None,
    values: ArrayLike | None,
    cmap: ColormapLike | None,
    norm: NormLike | object | None,
    vmin: float | None,
    vmax: float | None,
    n_expected: int,
    buffers: dict[str, Any],
    meta: dict[str, Any],
    *,
    default_color: str = "#3b82f6",
) -> tuple[np.ndarray | None, str | None]:
    """Populate binary color buffers or JSON `color`/`map` metadata for mesh/points/isosurface."""
    if values is not None:
        v_arr = np.ascontiguousarray(np.asarray(values), dtype=np.dtype("<f4")).reshape(
            -1
        )
        if v_arr.size != n_expected:
            raise ValueError(
                f"values length ({v_arr.size}) must match item count ({n_expected})"
            )
        buffers["color_values"] = v_arr
        smap = _build_scalar_map(cmap, norm, vmin, vmax)
        meta["map"] = smap
        return v_arr, smap["colormap"]

    if color is None:
        if cmap is not None:
            smap = _build_scalar_map(cmap, norm, vmin, vmax)
            meta["map"] = smap
            return None, smap["colormap"]
        meta["color"] = _rgba_dict(default_color)
        return None, None

    if isinstance(color, str):
        meta["color"] = _rgba_dict(color)
        return None, None

    c_arr = np.asarray(color)
    if (
        c_arr.ndim == 1
        and c_arr.size in (3, 4)
        and np.issubdtype(c_arr.dtype, np.number)
    ):
        meta["color"] = _rgba_dict(tuple(float(v) for v in c_arr))
        return None, None

    if c_arr.ndim == 2 and c_arr.shape[0] == n_expected and c_arr.shape[1] in (3, 4):
        if c_arr.dtype == np.uint8 and c_arr.shape[1] == 4:
            buffers["colors"] = np.ascontiguousarray(c_arr)
        else:
            cf = np.asarray(c_arr, dtype=np.dtype("<f4"))
            if cf.shape[1] == 3:
                rgba = np.empty((n_expected, 4), dtype=np.dtype("<f4"))
                rgba[:, :3] = cf
                rgba[:, 3] = 1.0
                buffers["colors_rgba32f"] = rgba
            else:
                buffers["colors_rgba32f"] = np.ascontiguousarray(cf)
        return None, None

    if (
        c_arr.ndim == 1
        and c_arr.size == n_expected
        and np.issubdtype(c_arr.dtype, np.number)
    ):
        v_arr = np.ascontiguousarray(c_arr, dtype=np.dtype("<f4"))
        buffers["color_values"] = v_arr
        smap = _build_scalar_map(cmap, norm, vmin, vmax)
        meta["map"] = smap
        return v_arr, smap["colormap"]

    raise ValueError(
        f"color must be a color string, RGB/RGBA tuple, per-vertex RGBA array of shape "
        f"({n_expected}, 3|4), or scalar array of length {n_expected}"
    )


def _normalize_extent6(
    extent: Sequence[float] | None, dims_xyz: tuple[int, int, int]
) -> list[float]:
    """Validate or derive a 6-element `[xmin, xmax, ymin, ymax, zmin, zmax]` spatial extent."""
    if extent is None:
        nx, ny, nz = dims_xyz
        return [0.0, float(nx), 0.0, float(ny), 0.0, float(nz)]
    ext = [float(v) for v in extent]
    if len(ext) != 6:
        raise ValueError(
            f"extent must have 6 finite values [xmin, xmax, ymin, ymax, zmin, zmax], got {len(ext)}"
        )
    if (
        any(not np.isfinite(v) for v in ext)
        or ext[0] >= ext[1]
        or ext[2] >= ext[3]
        or ext[4] >= ext[5]
    ):
        raise ValueError(f"extent {ext} must be finite with min < max on every axis")
    return ext


def _normalize_wireframe(
    wireframe: bool | str | Mapping[str, Any] | None,
) -> dict[str, object] | None:
    """Convert wireframe shorthand (`True`, color string, or style dict) into `WireStyle` JSON."""
    if wireframe is None or wireframe is False:
        return None
    if wireframe is True:
        return {"color": _rgba_dict("#1f2937"), "width_pt": 0.6, "alpha": 0.8}
    if isinstance(wireframe, str):
        return {"color": _rgba_dict(wireframe), "width_pt": 0.6, "alpha": 0.8}
    if isinstance(wireframe, Mapping):
        return {
            "color": _rgba_dict(wireframe.get("color", "#1f2937")),
            "width_pt": float(
                wireframe.get("width_pt", wireframe.get("linewidth", 0.6))
            ),
            "alpha": float(wireframe.get("alpha", 1.0)),
        }
    raise ValueError(
        f"wireframe must be bool, color string, dict, or None, got {wireframe!r}"
    )


if TYPE_CHECKING:
    from ._typing_protocols import _AxesMixinHost as _MixinBase
else:
    _MixinBase = object


class _AxesLayers3DMixin(_MixinBase):
    """Unified v0.8.0 3D layer and image-cube plotting methods mixed onto :class:`Axes`."""

    def _ensure_3d_layer_axes(self) -> None:
        if not getattr(self, "_is_3d", False):
            self._is_3d = True
            self._handle.set_camera3d(self._id)

    def _submit_layer(
        self,
        meta: dict[str, object],
        buffers: dict[str, object],
        *,
        is_3d: bool,
    ) -> None:
        if is_3d:
            self._ensure_3d_layer_axes()
        self._handle.add_layer(
            self._id, json.dumps(meta, separators=(",", ":")), buffers
        )

    def _make_layer_mappable(
        self,
        values: np.ndarray | None,
        cmap_name: str | None,
        vmin: float | None,
        vmax: float | None,
        *,
        levels: list[float] | None = None,
    ) -> Mappable:
        eff_cmap = cmap_name or _resolve_cmap_name(None)
        sample_vals = (
            values if values is not None else np.array([0.0, 1.0], dtype=np.float32)
        )
        if hasattr(self, "_record_mappable"):
            return self._record_mappable(
                sample_vals, eff_cmap, vmin, vmax, levels=levels
            )
        fin = sample_vals[np.isfinite(sample_vals)]
        dmin = float(np.min(fin)) if fin.size > 0 else 0.0
        dmax = float(np.max(fin)) if fin.size > 0 else 1.0
        return Mappable(
            colormap=eff_cmap,
            vmin=float(vmin) if vmin is not None else dmin,
            vmax=float(vmax) if vmax is not None else dmax,
            axes_id=self._id,
            levels=levels,
        )

    def mesh(
        self,
        positions: np.ndarray | Sequence[Sequence[float]],
        indices: np.ndarray | Sequence[Sequence[int]],
        *,
        normals: np.ndarray | Sequence[Sequence[float]] | None = None,
        color: str | Sequence[float] | np.ndarray | None = None,
        values: np.ndarray | Sequence[float] | None = None,
        cmap: str | Colormap | None = None,
        norm: str | Mapping[str, object] | object | None = None,
        vmin: float | None = None,
        vmax: float | None = None,
        shading: str = "smooth",
        wireframe: bool | str | Mapping[str, object] | None = None,
        alpha: float = 1.0,
        label: str | None = None,
        zorder: int = 0,
    ) -> Mappable:
        """Attach an indexed 3D triangle mesh layer (`LayerSpec::Mesh`) via binary buffers.

        Parameters
        ----------
        positions : array-like of shape (N, 3), dtype float32
            Vertex positions `[x, y, z]` passed via binary buffers without JSON encoding.
        indices : array-like of shape (M, 3), dtype uint32
            Zero-based triangle vertex index triples referencing rows of `positions`.
        normals : array-like of shape (N, 3), dtype float32, optional
            Optional per-vertex normals; `None` computes area-weighted smooth normals in core.
        color : str, tuple, or array-like, optional
            Uniform color, per-vertex `(N, 3|4)` RGBA array, or length-`N` scalar array.
        values : array-like of shape (N,), dtype float32, optional
            Per-vertex scalar values mapped through `cmap` and `norm` (overrides `color`).
        cmap : str or Colormap, optional
            Colormap name or `Colormap` instance used when coloring by scalar `values`.
        norm : str, Norm, or dict, optional
            Scalar normalization (`"linear"`, `"log"`, or a Plotato `Norm` object/dict).
        vmin : float, optional
            Explicit lower scalar bound for colormap normalization (`None` auto-scales).
        vmax : float, optional
            Explicit upper scalar bound for colormap normalization (`None` auto-scales).
        shading : {'smooth', 'flat', 'unlit'}, default 'smooth'
            Surface lighting model shared identically between GPU and CPU renderers.
        wireframe : bool, str, or dict, optional
            Optional edge wireframe overlay (`True`, color string, or `{color, width_pt, alpha}`).
        alpha : float, default 1.0
            Global layer opacity clamped to `[0.0, 1.0]`.
        label : str, optional
            Optional legend label for the mesh layer.
        zorder : int, default 0
            Drawing z-order metadata for the layer.

        Returns
        -------
        Mappable
            Mappable handle recording the resolved colormap and scalar limits for `colorbar()`.

        Examples
        --------
        ```python
        import numpy as np
        import plotato as plt

        theta = np.linspace(0.0, 2.0 * np.pi, 32, endpoint=False, dtype=np.float32)
        phi = np.linspace(0.15, np.pi - 0.15, 18, dtype=np.float32)
        tt, pp = np.meshgrid(theta, phi)
        r = 1.0 + 0.18 * np.sin(3.0 * tt) * np.sin(pp)
        positions = np.column_stack([(r * np.sin(pp) * np.cos(tt)).ravel(), (r * np.sin(pp) * np.sin(tt)).ravel(), (r * np.cos(pp)).ravel()]).astype(np.float32)
        ny, nx = tt.shape
        tris = [[j * nx + i, j * nx + (i + 1) % nx, (j + 1) * nx + i] for j in range(ny - 1) for i in range(nx)]
        fig, ax = plt.subplots(figsize=(5.0, 4.0))
        ax.mesh(positions, np.asarray(tris, dtype=np.uint32), values=positions[:, 2], cmap="Viridis", shading="smooth", label="Harmonic shell")
        ax.format(xlabel="Coordinate ($x$)", ylabel="Coordinate ($y$)")
        ```
        """
        pos = _as_c_f32(positions, "positions", expected_ndim=2)
        if pos.shape[1] != 3:
            raise ValueError(f"positions must have shape (N, 3), got {pos.shape}")
        idx = _as_c_u32(indices, "indices", expected_ndim=2)
        if idx.shape[1] != 3:
            raise ValueError(f"indices must have shape (M, 3), got {idx.shape}")
        if int(idx.max()) >= pos.shape[0]:
            raise ValueError(
                f"indices contains vertex {int(idx.max())} >= vertex count {pos.shape[0]}"
            )
        shading_key = str(shading).strip().lower()
        if shading_key not in _VALID_SHADING:
            raise ValueError(
                f"shading must be one of {sorted(_VALID_SHADING)}, got {shading!r}"
            )
        buffers: dict[str, object] = {"positions": pos, "indices": idx}
        if normals is not None:
            nrm = _as_c_f32(normals, "normals", expected_ndim=2)
            if nrm.shape != pos.shape:
                raise ValueError(
                    f"normals shape {nrm.shape} must match positions shape {pos.shape}"
                )
            buffers["normals"] = nrm
        meta: dict[str, object] = {
            "kind": "mesh",
            "shading": shading_key,
            "common": {"label": label, "alpha": float(alpha), "zorder": int(zorder)},
        }
        if (wf := _normalize_wireframe(wireframe)) is not None:
            meta["wireframe"] = wf
        val_arr, cmap_name = _encode_layer_color(
            color, values, cmap, norm, vmin, vmax, pos.shape[0], buffers, meta
        )
        self._submit_layer(meta, buffers, is_3d=True)
        return self._make_layer_mappable(val_arr, cmap_name, vmin, vmax)

    def points3d(
        self,
        positions: np.ndarray | Sequence[Sequence[float]],
        *,
        color: str | Sequence[float] | np.ndarray | None = None,
        values: np.ndarray | Sequence[float] | None = None,
        cmap: str | Colormap | None = None,
        norm: str | Mapping[str, object] | object | None = None,
        vmin: float | None = None,
        vmax: float | None = None,
        radius_pt: float = 3.0,
        radii_pt: np.ndarray | Sequence[float] | None = None,
        alpha: float = 1.0,
        label: str | None = None,
        zorder: int = 0,
    ) -> Mappable:
        """Attach an instanced 3D point cloud layer (`LayerSpec::Points`) via binary buffers.

        Parameters
        ----------
        positions : array-like of shape (N, 3), dtype float32
            Point centers `[x, y, z]` passed via binary buffers without JSON serialization.
        color : str, tuple, or array-like, optional
            Uniform color, per-point `(N, 3|4)` RGBA array, or length-`N` scalar array.
        values : array-like of shape (N,), dtype float32, optional
            Per-point scalar values mapped through `cmap` and `norm` (overrides `color`).
        cmap : str or Colormap, optional
            Colormap name or `Colormap` instance used when coloring by scalar `values`.
        norm : str, Norm, or dict, optional
            Scalar normalization (`"linear"`, `"log"`, or a Plotato `Norm` object/dict).
        vmin : float, optional
            Explicit lower scalar bound for colormap normalization (`None` auto-scales).
        vmax : float, optional
            Explicit upper scalar bound for colormap normalization (`None` auto-scales).
        radius_pt : float, default 3.0
            Uniform screen-space point disc radius in typographic points when `radii_pt` is `None`.
        radii_pt : array-like of shape (N,), dtype float32, optional
            Optional per-point radii in typographic points matching the number of points `N`.
        alpha : float, default 1.0
            Global opacity multiplier clamped to `[0.0, 1.0]`.
        label : str, optional
            Optional legend label for the point cloud.
        zorder : int, default 0
            Drawing z-order metadata for the layer.

        Returns
        -------
        Mappable
            Mappable handle recording the resolved colormap and scalar limits for `colorbar()`.

        Examples
        --------
        ```python
        import numpy as np
        import plotato as plt

        rng = np.random.default_rng(7)
        t = np.linspace(0.0, 8.0 * np.pi, 400, dtype=np.float32)
        radial = (1.0 + 0.35 * np.cos(0.5 * t)).astype(np.float32)
        positions = np.column_stack([radial * np.cos(t) + rng.normal(0.0, 0.04, t.size), radial * np.sin(t) + rng.normal(0.0, 0.04, t.size), t / (8.0 * np.pi)]).astype(np.float32)
        fig, ax = plt.subplots(figsize=(5.0, 4.0))
        ax.points3d(positions, values=positions[:, 2], cmap="Plasma", radius_pt=2.5, label="Helical trajectory")
        ax.format(xlabel="Position ($x$)", ylabel="Position ($y$)")
        ```
        """
        pos = _as_c_f32(positions, "positions", expected_ndim=2)
        if pos.shape[1] != 3:
            raise ValueError(f"positions must have shape (N, 3), got {pos.shape}")
        if not np.isfinite(radius_pt) or radius_pt <= 0.0:
            raise ValueError(f"radius_pt must be finite and positive, got {radius_pt}")
        buffers: dict[str, object] = {"positions": pos}
        if radii_pt is not None:
            rad = _as_c_f32(radii_pt, "radii_pt", expected_ndim=1)
            if rad.shape[0] != pos.shape[0]:
                raise ValueError(
                    f"radii_pt length ({rad.shape[0]}) must match point count ({pos.shape[0]})"
                )
            buffers["radii_pt"] = rad
        meta: dict[str, object] = {
            "kind": "points",
            "radius_pt": float(radius_pt),
            "common": {"label": label, "alpha": float(alpha), "zorder": int(zorder)},
        }
        val_arr, cmap_name = _encode_layer_color(
            color, values, cmap, norm, vmin, vmax, pos.shape[0], buffers, meta
        )
        self._submit_layer(meta, buffers, is_3d=True)
        return self._make_layer_mappable(val_arr, cmap_name, vmin, vmax)

    def volume(
        self,
        data: np.ndarray,
        *,
        extent: Sequence[float] | None = None,
        cmap: str | Colormap = "Viridis",
        norm: str | Mapping[str, Any] | object = "linear",
        vmin: float | None = None,
        vmax: float | None = None,
        opacity: Sequence[Sequence[float]] | None = None,
        mode: str = "alpha",
        quality: float = 2.0,
        alpha: float = 1.0,
        label: str | None = None,
        zorder: int = 0,
    ) -> Mappable:
        r"""Attach a 3D volumetric scalar field (`LayerSpec::Volume`) via binary buffers.

        Parameters
        ----------
        data : numpy.ndarray of shape (nz, ny, nx), dtype float32
            3D scalar voxel volume in z-major `[z, y, x]` layout passed via binary buffers.
        extent : sequence of 6 float, optional
            World data bounds `[xmin, xmax, ymin, ymax, zmin, zmax]`, defaulting to `[0, nx, 0, ny, 0, nz]`.
        cmap : str or Colormap, default 'Viridis'
            Colormap name or `Colormap` instance applied through the 4096-entry transfer table.
        norm : str, Norm, or dict, default 'linear'
            Scalar normalization (`"linear"`, `"log"`, or a Plotato `Norm` object/dict).
        vmin : float, optional
            Explicit lower scalar window bound (`None` uses the volume's finite minimum).
        vmax : float, optional
            Explicit upper scalar window bound (`None` uses the volume's finite maximum).
        opacity : sequence of (u, alpha) pairs, optional
            Monotone piecewise-linear opacity control points in `[0, 1]` (default `[(0, 0), (1, 1)]`).
        mode : {'alpha', 'mip', 'shaded'}, default 'alpha'
            Raymarching mode: direct volume rendering (`"alpha"`), MIP (`"mip"`), or `"shaded"`.
        quality : float, default 2.0
            Raymarching sampling rate in samples per voxel (must be positive and finite).
        alpha : float, default 1.0
            Global volume opacity multiplier in `[0.0, 1.0]`.
        label : str, optional
            Optional legend label for the volume layer.
        zorder : int, default 0
            Drawing z-order metadata for the layer.

        Returns
        -------
        Mappable
            Mappable handle recording the volume colormap and resolved scalar window.

        Examples
        --------
        ```python
        import numpy as np
        import plotato as plt

        coords = np.linspace(-1.0, 1.0, 16, dtype=np.float32)
        zz, yy, xx = np.meshgrid(coords, coords, coords, indexing="ij")
        density = np.exp(-3.5 * (xx**2 + yy**2 + zz**2)).astype(np.float32)
        fig, ax = plt.subplots(figsize=(5.0, 4.0))
        ax.volume(density, extent=(-1.0, 1.0, -1.0, 1.0, -1.0, 1.0), cmap="Inferno", opacity=((0.0, 0.0), (0.35, 0.15), (1.0, 0.95)), mode="shaded", label="Gaussian cloud")
        ax.format(xlabel=r"X ($\mu$m)", ylabel=r"Y ($\mu$m)")
        ```
        """
        vol = _as_c_f32(data, "data", expected_ndim=3)
        nz, ny, nx = (int(vol.shape[0]), int(vol.shape[1]), int(vol.shape[2]))
        mode_key = str(mode).strip().lower()
        if mode_key not in _VALID_VOLUME_MODES:
            raise ValueError(
                f"mode must be one of {sorted(_VALID_VOLUME_MODES)}, got {mode!r}"
            )
        if not np.isfinite(quality) or quality <= 0.0:
            raise ValueError(f"quality must be finite and positive, got {quality}")
        smap = _build_scalar_map(cmap, norm, vmin, vmax)
        op_pts = (
            [[0.0, 0.0], [1.0, 1.0]]
            if opacity is None
            else [[float(pt[0]), float(pt[1])] for pt in opacity]
        )
        meta = {
            "kind": "volume",
            "dims": [nx, ny, nz],
            "extent": _normalize_extent6(extent, (nx, ny, nz)),
            "map": smap,
            "opacity": op_pts,
            "mode": mode_key,
            "quality": float(quality),
            "common": {"label": label, "alpha": float(alpha), "zorder": int(zorder)},
        }
        self._submit_layer(meta, {"values": vol}, is_3d=True)
        return self._make_layer_mappable(vol, smap["colormap"], vmin, vmax)

    def isosurface(
        self,
        data: np.ndarray,
        levels: float | Sequence[float],
        *,
        extent: Sequence[float] | None = None,
        color: str | Sequence[float] | np.ndarray | None = None,
        cmap: str | Colormap = "Viridis",
        norm: str | Mapping[str, Any] | object = "linear",
        vmin: float | None = None,
        vmax: float | None = None,
        shading: str = "smooth",
        alpha: float = 1.0,
        label: str | None = None,
        zorder: int = 0,
    ) -> Mappable:
        r"""Attach a 3D marching-cubes isosurface layer (`LayerSpec::Isosurface`) via binary buffers.

        Parameters
        ----------
        data : numpy.ndarray of shape (nz, ny, nx), dtype float32
            3D scalar field in z-major `[z, y, x]` layout passed via binary buffers.
        levels : float or sequence of float
            One or more finite iso-value thresholds at which surfaces are extracted.
        extent : sequence of 6 float, optional
            World data bounds `[xmin, xmax, ymin, ymax, zmin, zmax]`, defaulting to `[0, nx, 0, ny, 0, nz]`.
        color : str, tuple, or array-like, optional
            Uniform color or per-level RGBA array; `None` maps each iso-level through `cmap` and `norm`.
        cmap : str or Colormap, default 'Viridis'
            Colormap name or `Colormap` instance used to color iso-levels when `color` is `None`.
        norm : str, Norm, or dict, default 'linear'
            Scalar normalization (`"linear"`, `"log"`, or a Plotato `Norm` object/dict).
        vmin : float, optional
            Explicit lower scalar bound for level coloring (`None` auto-scales across levels).
        vmax : float, optional
            Explicit upper scalar bound for level coloring (`None` auto-scales across levels).
        shading : {'smooth', 'flat', 'unlit'}, default 'smooth'
            Surface shading model applied to extracted marching-cubes triangles.
        alpha : float, default 1.0
            Global surface opacity in `[0.0, 1.0]`.
        label : str, optional
            Optional legend label for the isosurface layer.
        zorder : int, default 0
            Drawing z-order metadata for the layer.

        Returns
        -------
        Mappable
            Mappable handle recording the resolved colormap, bounds, and iso-levels.

        Examples
        --------
        ```python
        import numpy as np
        import plotato as plt

        grid = np.linspace(-2.0, 2.0, 18, dtype=np.float32)
        zz, yy, xx = np.meshgrid(grid, grid, grid, indexing="ij")
        potential = (np.sin(xx) * np.cos(yy) + np.sin(yy) * np.cos(zz) + np.sin(zz) * np.cos(xx)).astype(np.float32)
        fig, ax = plt.subplots(figsize=(5.0, 4.0))
        ax.isosurface(potential, levels=(-0.4, 0.4), extent=(-2.0, 2.0, -2.0, 2.0, -2.0, 2.0), cmap="RdBu_r", alpha=0.85, label="Gyroid")
        ax.format(xlabel=r"X ($\AA$)", ylabel=r"Y ($\AA$)")
        ```
        """
        vol = _as_c_f32(data, "data", expected_ndim=3)
        nz, ny, nx = (int(vol.shape[0]), int(vol.shape[1]), int(vol.shape[2]))
        lvl_list = (
            [float(levels)]
            if isinstance(levels, (int, float, np.number))
            else [float(v) for v in levels]
        )
        if not lvl_list or any(not np.isfinite(v) for v in lvl_list):
            raise ValueError("levels must be a non-empty sequence of finite floats")
        shading_key = str(shading).strip().lower()
        if shading_key not in _VALID_SHADING:
            raise ValueError(
                f"shading must be one of {sorted(_VALID_SHADING)}, got {shading!r}"
            )
        buffers: dict[str, Any] = {"values": vol}
        meta: dict[str, Any] = {
            "kind": "isosurface",
            "dims": [nx, ny, nz],
            "extent": _normalize_extent6(extent, (nx, ny, nz)),
            "levels": lvl_list,
            "shading": shading_key,
            "common": {"label": label, "alpha": float(alpha), "zorder": int(zorder)},
        }
        if color is None:
            smap = _build_scalar_map(cmap, norm, vmin, vmax)
            meta["map"] = smap
            cmap_name: str | None = smap["colormap"]
        else:
            _, cmap_name = _encode_layer_color(
                color, None, cmap, norm, vmin, vmax, len(lvl_list), buffers, meta
            )
        self._submit_layer(meta, buffers, is_3d=True)
        return self._make_layer_mappable(vol, cmap_name, vmin, vmax, levels=lvl_list)

    def image_cube(
        self,
        data: np.ndarray,
        *,
        extent: Sequence[float] | None = None,
        axis: str = "z",
        index: int = 0,
        time: int = 0,
        cmap: str | Colormap = "Viridis",
        norm: str | Mapping[str, Any] | object = "linear",
        vmin: float | None = None,
        vmax: float | None = None,
        interpolation: str = "bilinear",
        alpha: float = 1.0,
        label: str | None = None,
        zorder: int = 0,
    ) -> Mappable:
        """Attach a 3D `[z, y, x]` or 4D `[t, z, y, x]` scalar image cube (`LayerSpec::Cube`).

        Parameters
        ----------
        data : numpy.ndarray of shape (nz, ny, nx) or (nt, nz, ny, nx), dtype float32
            3D or 4D scalar image cube in `[t, z, y, x]` order (`nt = 1` for 3D) sent via binary buffers.
        extent : sequence of 6 float, optional
            Spatial bounds `[xmin, xmax, ymin, ymax, zmin, zmax]`, defaulting to `[0, nx, 0, ny, 0, nz]`.
        axis : {'x', 'y', 'z'}, default 'z'
            Normal axis orthogonal to the active 2D slice plane (`SliceView.axis`).
        index : int, default 0
            Zero-based spatial slice index along `axis` (`SliceView.index`).
        time : int, default 0
            Zero-based time step index `t` (`SliceView.time`, must be `0` for 3D cubes).
        cmap : str or Colormap, default 'Viridis'
            Colormap name or `Colormap` instance shared consistently across all slices.
        norm : str, Norm, or dict, default 'linear'
            Scalar normalization (`"linear"`, `"log"`, or a Plotato `Norm` object/dict).
        vmin : float, optional
            Explicit lower scalar limit (`None` uses the whole-cube finite minimum across all slices).
        vmax : float, optional
            Explicit upper scalar limit (`None` uses the whole-cube finite maximum across all slices).
        interpolation : {'bilinear', 'nearest'}, default 'bilinear'
            Resampling filter used when rendering the active 2D slice plane.
        alpha : float, default 1.0
            Global slice opacity in `[0.0, 1.0]`.
        label : str, optional
            Optional legend label for the image cube layer.
        zorder : int, default 0
            Drawing z-order inside 2D axes.

        Returns
        -------
        Mappable
            Mappable handle recording the whole-cube scalar bounds and colormap for `colorbar()`.

        Examples
        --------
        ```python
        import numpy as np
        import plotato as plt

        t_steps = np.linspace(0.0, 1.0, 4, dtype=np.float32)[:, None, None, None]
        z_ax = np.linspace(-1.0, 1.0, 8, dtype=np.float32)[None, :, None, None]
        y_ax = np.linspace(-1.0, 1.0, 16, dtype=np.float32)[None, None, :, None]
        x_ax = np.linspace(-1.0, 1.0, 16, dtype=np.float32)[None, None, None, :]
        tomogram = (np.exp(-2.5 * (x_ax**2 + y_ax**2 + z_ax**2)) * (0.6 + 0.4 * t_steps)).astype(np.float32)
        fig, ax = plt.subplots(figsize=(4.8, 4.0))
        ax.image_cube(tomogram, extent=(-1.0, 1.0, -1.0, 1.0, -1.0, 1.0), axis="z", index=4, time=2, cmap="Magma", label="Cryo-EM stack")
        ax.format(xlabel="X (nm)", ylabel="Y (nm)")
        ```
        """
        arr = _as_c_f32(data, "data", expected_ndim=(3, 4))
        nt, nz, ny, nx = (
            (1, *arr.shape) if arr.ndim == 3 else tuple(int(s) for s in arr.shape)
        )
        axis_key = str(axis).strip().lower()
        if axis_key not in _VALID_SLICE_AXES:
            raise ValueError(
                f"axis must be one of {sorted(_VALID_SLICE_AXES)}, got {axis!r}"
            )
        interp_key = str(interpolation).strip().lower()
        if interp_key not in _VALID_INTERP:
            raise ValueError(
                f"interpolation must be 'bilinear' or 'nearest', got {interpolation!r}"
            )
        if index < 0 or time < 0:
            raise ValueError(f"index ({index}) and time ({time}) must be non-negative")
        smap = _build_scalar_map(cmap, norm, vmin, vmax)
        meta = {
            "kind": "cube",
            "dims": [int(nt), int(nz), int(ny), int(nx)],
            "extent": _normalize_extent6(extent, (int(nx), int(ny), int(nz))),
            "view": {"axis": axis_key, "index": int(index), "time": int(time)},
            "map": smap,
            "interpolation": "Nearest"
            if interp_key in ("nearest", "none")
            else "Bilinear",
            "common": {"label": label, "alpha": float(alpha), "zorder": int(zorder)},
        }
        self._submit_layer(meta, {"data": arr}, is_3d=False)
        return self._make_layer_mappable(arr, smap["colormap"], vmin, vmax)
