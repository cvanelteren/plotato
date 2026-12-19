"""Figure, AxesGrid, and top-level `subplots` / `figure` entrypoints for MegaPlot."""

from __future__ import annotations

import json
import os
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from ._megaplot import (
    FigureHandle,
    available_backends,
    available_geo_projections,
)
from .axes import Axes, Mappable

_BACKEND_ALIASES: dict[str, str] = {
    "auto": "auto",
    "wgpu-fast": "wgpu-fast",
    "wgpu_fast": "wgpu-fast",
    "fast": "wgpu-fast",
    "gpu-fast": "wgpu-fast",
    "gpu_fast": "wgpu-fast",
    "wgpu-quality": "wgpu-quality",
    "wgpu_quality": "wgpu-quality",
    "quality": "wgpu-quality",
    "gpu": "wgpu-quality",
    "wgpu": "wgpu-quality",
    "svg": "svg",
    "pdf": "pdf",
    "html": "html",
    "typst": "typst",
    "typ": "typst",
    "latex": "typst",
}

_CURRENT_BACKEND: str = "auto"


def _normalize_backend(name: str) -> str:
    if not isinstance(name, str):
        raise TypeError(f"backend name must be a str, got {type(name).__name__}")
    key = name.strip().lower()
    if key not in _BACKEND_ALIASES:
        raise ValueError(
            f"Unknown backend {name!r}; expected one of {available_backends()}"
        )
    return _BACKEND_ALIASES[key]


def set_backend(name: str) -> str:
    """Set the global default MegaPlot rendering backend."""
    global _CURRENT_BACKEND
    _CURRENT_BACKEND = _normalize_backend(name)
    return _CURRENT_BACKEND


def get_backend() -> str:
    """Return the currently active global MegaPlot rendering backend."""
    return _CURRENT_BACKEND


def _norm_index(idx: int, length: int) -> int:
    i = int(idx)
    if i < 0:
        i += length
    if i < 0 or i >= length:
        raise IndexError(f"index {idx} out of bounds for axis with size {length}")
    return i


def _slice_indices(spec: Any, length: int) -> list[int]:
    if isinstance(spec, (int, np.integer)):
        return [_norm_index(int(spec), length)]
    if isinstance(spec, slice):
        return list(range(*spec.indices(length)))
    raise TypeError(f"invalid grid index type: {type(spec).__name__}")


def _parse_span_range(spec: Any, length: int) -> tuple[int, int]:
    if spec is None:
        return 0, length - 1
    if isinstance(spec, (int, np.integer)):
        idx = _norm_index(int(spec), length)
        return idx, idx
    if isinstance(spec, slice):
        idxs = list(range(*spec.indices(length)))
        if not idxs:
            raise ValueError("empty span slice")
        return idxs[0], idxs[-1]
    if isinstance(spec, Sequence) and len(spec) == 2:
        a = _norm_index(int(spec[0]), length)
        b = _norm_index(int(spec[1]), length)
        return (min(a, b), max(a, b))
    raise TypeError(f"invalid span range specification: {spec!r}")


class AxesGrid:
    """1D and 2D indexable container of `Axes` with broadcast `.format(...)` support."""

    def __init__(self, axes: Sequence[Axes], nrows: int, ncols: int) -> None:
        self._axes = list(axes)
        self._nrows = int(nrows)
        self._ncols = int(ncols)
        if len(self._axes) != self._nrows * self._ncols:
            raise ValueError(
                f"expected {self._nrows * self._ncols} axes, got {len(self._axes)}"
            )
        self._grid: list[list[Axes]] = [
            self._axes[r * self._ncols : (r + 1) * self._ncols]
            for r in range(self._nrows)
        ]

    @property
    def shape(self) -> tuple[int, int]:
        return (self._nrows, self._ncols)

    @property
    def flat(self) -> list[Axes]:
        return list(self._axes)

    def __len__(self) -> int:
        return len(self._axes)

    def __iter__(self) -> Iterator[Axes]:
        return iter(self._axes)

    def __repr__(self) -> str:
        return f"AxesGrid(shape=({self._nrows}, {self._ncols}))"

    def __getitem__(self, key: Any) -> Axes | AxesGrid:
        if isinstance(key, tuple):
            if len(key) != 2:
                raise IndexError("AxesGrid expects at most 2 indices (row, col)")
            r_key, c_key = key
            if isinstance(r_key, (int, np.integer)) and isinstance(c_key, (int, np.integer)):
                r = _norm_index(int(r_key), self._nrows)
                c = _norm_index(int(c_key), self._ncols)
                return self._grid[r][c]
            rows = _slice_indices(r_key, self._nrows)
            cols = _slice_indices(c_key, self._ncols)
            sub = [self._grid[r][c] for r in rows for c in cols]
            return AxesGrid(sub, len(rows), len(cols))

        if isinstance(key, (int, np.integer)):
            if self._nrows == 1 or self._ncols == 1:
                idx = _norm_index(int(key), len(self._axes))
                return self._axes[idx]
            r = _norm_index(int(key), self._nrows)
            return AxesGrid(self._grid[r], 1, self._ncols)

        if isinstance(key, slice):
            if self._nrows == 1 or self._ncols == 1:
                sub = self._axes[key]
                if self._nrows == 1:
                    return AxesGrid(sub, 1, len(sub))
                return AxesGrid(sub, len(sub), 1)
            rows = list(range(*key.indices(self._nrows)))
            sub = [self._grid[r][c] for r in rows for c in range(self._ncols)]
            return AxesGrid(sub, len(rows), self._ncols)

        raise TypeError(f"AxesGrid indices must be integers, slices, or 2-tuples, not {type(key).__name__}")

    def format(self, **kwargs: Any) -> AxesGrid:
        """Broadcast `ax.format(**kwargs)` across every axes in this grid."""
        for ax in self._axes:
            ax.format(**kwargs)
        return self


class Figure:
    """High-level MegaPlot figure wrapping `FigureHandle`."""

    def __init__(
        self,
        handle: FigureHandle,
        nrows: int = 1,
        ncols: int = 1,
        axes_list: list[Axes] | None = None,
        backend: str | None = None,
    ) -> None:
        self._handle = handle
        self._nrows = int(nrows)
        self._ncols = int(ncols)
        self._backend: str | None = (
            _normalize_backend(backend) if backend is not None else None
        )
        if axes_list is not None:
            self._axes = list(axes_list)
        else:
            self._axes = [Axes(self, handle, ax_id) for ax_id in handle.axes_ids()]
        self._grid = (
            AxesGrid(self._axes, self._nrows, self._ncols)
            if len(self._axes) == self._nrows * self._ncols
            else None
        )

    def __repr__(self) -> str:
        return f"Figure(grid=({self._nrows}, {self._ncols}), axes={len(self._axes)})"

    @property
    def axes(self) -> list[Axes]:
        return list(self._axes)

    @property
    def handle(self) -> FigureHandle:
        return self._handle

    def suptitle(self, title: str | None) -> Figure:
        """Set or clear the figure suptitle."""
        self._handle.set_suptitle(title)
        return self

    def format(
        self,
        *,
        suptitle: str | None = None,
        abc: bool | str | None = None,
        abc_loc: str | None = None,
        theme: str | None = None,
        dpi: float | None = None,
        size_in: tuple[float, float] | None = None,
        figsize: tuple[float, float] | None = None,
        **axes_kwargs: Any,
    ) -> Figure:
        """Configure figure-level settings and broadcast any axes-level kwargs to all subplots."""
        if suptitle is not None:
            self._handle.set_suptitle(suptitle)
        if abc is not None:
            if abc is False:
                self._handle.set_abc(None, None)
            elif abc is True:
                self._handle.set_abc("a", abc_loc)
            else:
                self._handle.set_abc(str(abc), abc_loc)
        if theme is not None:
            self._handle.set_theme(theme)
        if dpi is not None:
            self._handle.set_dpi(float(dpi))
        sz = size_in if size_in is not None else figsize
        if sz is not None:
            self._handle.set_size_in(float(sz[0]), float(sz[1]))
        if axes_kwargs:
            for ax in self._axes:
                ax.format(**axes_kwargs)
        return self

    def _resolve_guide_target(
        self,
        span: Any = None,
        row: Any = None,
        col: Any = None,
        rows: Any = None,
        cols: Any = None,
        ax: Axes | int | None = None,
    ) -> tuple[str, int | None, int | None, int | None, int | None, int | None]:
        if ax is not None:
            ax_id = ax._id if isinstance(ax, Axes) else int(ax)
            return ("axes", ax_id, None, None, None, None)
        if span is not None:
            if isinstance(span, Axes):
                return ("axes", span._id, None, None, None, None)
            if isinstance(span, Sequence) and not isinstance(span, (str, bytes)):
                if len(span) == 4:
                    r0 = _norm_index(int(span[0]), self._nrows)
                    r1 = _norm_index(int(span[1]), self._nrows)
                    c0 = _norm_index(int(span[2]), self._ncols)
                    c1 = _norm_index(int(span[3]), self._ncols)
                    return ("span", None, min(r0, r1), max(r0, r1), min(c0, c1), max(c0, c1))
                if len(span) == 2:
                    r0, r1 = _parse_span_range(span[0], self._nrows)
                    c0, c1 = _parse_span_range(span[1], self._ncols)
                    return ("span", None, r0, r1, c0, c1)
            raise ValueError(f"invalid span specification: {span!r}")
        if any(v is not None for v in (row, col, rows, cols)):
            r0, r1 = _parse_span_range(rows if rows is not None else row, self._nrows)
            c0, c1 = _parse_span_range(cols if cols is not None else col, self._ncols)
            return ("span", None, r0, r1, c0, c1)
        return ("figure", None, None, None, None, None)

    def colorbar(
        self,
        mappable: Mappable | None = None,
        *,
        loc: str = "r",
        side: str | None = None,
        span: Any = None,
        row: Any = None,
        col: Any = None,
        rows: Any = None,
        cols: Any = None,
        ax: Axes | int | None = None,
        cmap: str | None = None,
        vmin: float | None = None,
        vmax: float | None = None,
        label: str | None = None,
        ticks: Any = None,
        width: float | None = None,
        pad: float | None = None,
    ) -> Figure:
        """Add a figure-level or spanning colorbar."""
        if mappable is None:
            for a in self._axes:
                if a._last_mappable is not None:
                    mappable = a._last_mappable
                    break
        target_kind, axes_id, r0, r1, c0, c1 = self._resolve_guide_target(
            span=span, row=row, col=col, rows=rows, cols=cols, ax=ax
        )
        resolved_cmap = cmap if cmap is not None else (mappable.colormap if mappable is not None else "Fire")
        resolved_vmin = float(vmin) if vmin is not None else (mappable.vmin if mappable is not None else 0.0)
        resolved_vmax = float(vmax) if vmax is not None else (mappable.vmax if mappable is not None else 1.0)

        self._handle.add_colorbar(
            target_kind=target_kind,
            axes_id=axes_id,
            row_start=r0,
            row_end=r1,
            col_start=c0,
            col_end=c1,
            side=side if side is not None else loc,
            colormap=resolved_cmap,
            vmin=resolved_vmin,
            vmax=resolved_vmax,
            label=label,
            ticks=ticks,
            width_pt=width,
            pad_pt=pad,
        )
        return self

    def legend(
        self,
        *,
        loc: str = "b",
        span: Any = None,
        row: Any = None,
        col: Any = None,
        rows: Any = None,
        cols: Any = None,
        ax: Axes | int | None = None,
        title: str | None = None,
        ncols: int | None = None,
        ncol: int | None = None,
        frameon: bool | None = None,
        fontsize: float | None = None,
        axes_ids: Sequence[int] | None = None,
    ) -> Figure:
        """Add a figure-level or spanning legend."""
        target_kind, axes_id, r0, r1, c0, c1 = self._resolve_guide_target(
            span=span, row=row, col=col, rows=rows, cols=cols, ax=ax
        )
        cols_val = ncols if ncols is not None else ncol
        self._handle.add_legend(
            target_kind=target_kind,
            axes_id=axes_id,
            row_start=r0,
            row_end=r1,
            col_start=c0,
            col_end=c1,
            loc=loc,
            title=title,
            ncols=cols_val,
            frameon=frameon,
            fontsize=fontsize,
            auto_entries_from_axes_ids=list(axes_ids) if axes_ids is not None else None,
        )
        return self

    # ------------------------------------------------------------------
    # Serialization & Export
    # ------------------------------------------------------------------

    def _effective_backend(self, backend: str | None) -> str:
        if backend is not None:
            return _normalize_backend(backend)
        if self._backend is not None:
            return self._backend
        return get_backend()

    def to_typst(self) -> str:
        """Render the figure to a self-contained Typst source string."""
        return self._handle.to_typst()

    def to_svg(self, backend: str | None = None) -> str:
        """Render the figure to a vector SVG string."""
        eff_b = self._effective_backend(backend)
        if eff_b == "typst":
            return self._handle.to_svg_with_backend(backend=eff_b)
        return self._handle.to_svg()

    def to_pdf(self, backend: str | None = None) -> bytes:
        """Render the figure to PDF bytes."""
        eff_b = self._effective_backend(backend)
        if eff_b == "typst":
            return self._handle.to_pdf_with_backend(backend=eff_b)
        return self._handle.to_pdf()

    def to_rgba(self, dpi: float | None = None, fast: bool | None = None) -> np.ndarray:
        """Render the figure directly to an `(H, W, 4)` `uint8` NumPy RGBA array (bypassing PNG encoding)."""
        eff_fast = fast
        if eff_fast is None:
            eff_b = self._effective_backend(None)
            if eff_b == "wgpu-quality":
                eff_fast = False
            elif eff_b == "wgpu-fast":
                eff_fast = True
        return self._handle.to_rgba(dpi=dpi, fast=eff_fast)

    def to_png(self, dpi: float | None = None, backend: str | None = None) -> bytes:
        """Render the figure to PNG bytes using the active or specified backend."""
        eff_b = self._effective_backend(backend)
        if eff_b in ("svg", "pdf", "html"):
            eff_b = "wgpu-quality"
        return self._handle.to_png_with_backend(dpi=dpi, backend=eff_b)

    def render(self, backend: str | None = None, dpi: float | None = None) -> bytes | str:
        """Render the figure using the specified or active global backend."""
        eff_b = self._effective_backend(backend)
        if eff_b == "svg":
            return self.to_svg()
        if eff_b == "pdf":
            return self.to_pdf()
        if eff_b == "html":
            return self.to_html()
        if eff_b == "typst":
            return self.to_typst()
        return self.to_png(dpi=dpi, backend=eff_b)

    def to_html(self) -> str:
        """Render the figure to a standalone interactive HTML document."""
        return self._handle.to_html()

    def to_json(self) -> str:
        """Serialize the figure specification to JSON."""
        return self._handle.to_json()

    def layout_json(self) -> str:
        """Solve and serialize the figure layout geometry to JSON."""
        return self._handle.layout_json()

    @classmethod
    def from_json(cls, json_str: str) -> Figure:
        """Deserialize a `Figure` from a JSON `FigureSpec` string."""
        handle = FigureHandle.from_json(json_str)
        parsed = json.loads(json_str)
        grid = parsed.get("grid", {})
        nrows = int(grid.get("nrows", 1))
        ncols = int(grid.get("ncols", 1))
        axes_specs = parsed.get("axes", [])
        axes_list = []
        for ax_spec in axes_specs:
            ax_id = int(ax_spec["id"])
            proj = ax_spec.get("projection", "Cartesian2D")
            is_3d = isinstance(proj, dict) and ("ThreeD" in proj or "Globe3D" in proj)
            axes_list.append(Axes(None, handle, ax_id, is_3d=is_3d))
        fig = cls(handle, nrows=nrows, ncols=ncols, axes_list=axes_list)
        for ax in fig._axes:
            ax._figure = fig
        return fig

    def save(
        self,
        path: str | os.PathLike[str],
        dpi: float | None = None,
        backend: str | None = None,
    ) -> Path:
        """Save the figure to disk, dispatching by extension (`.svg`, `.pdf`, `.png`, `.html`, `.typ`, `.json`)."""
        out = Path(path)
        ext = out.suffix.lower()
        if ext == ".svg":
            out.write_text(self.to_svg(backend=backend), encoding="utf-8")
        elif ext == ".pdf":
            out.write_bytes(self.to_pdf(backend=backend))
        elif ext == ".png":
            out.write_bytes(self.to_png(dpi=dpi, backend=backend))
        elif ext in (".html", ".htm"):
            out.write_text(self.to_html(), encoding="utf-8")
        elif ext == ".typ":
            out.write_text(self.to_typst(), encoding="utf-8")
        elif ext == ".json":
            out.write_text(self.to_json(), encoding="utf-8")
        else:
            raise ValueError(
                f"Unsupported export extension {ext!r}; expected .svg, .pdf, .png, .html, .typ, or .json"
            )
        return out

    # Jupyter rich display protocol
    def _repr_svg_(self) -> str:
        return self.to_svg()

    def _repr_html_(self) -> str:
        return self.to_html()


_GEO_PROJECTION_ALIASES = {
    "platecarree",
    "plate_carree",
    "plate-carree",
    "equirectangular",
    "mercator",
    "robinson",
    "mollweide",
    "orthographic",
    "ortho",
    "equal_earth",
    "equalearth",
    "equal-earth",
}


def _apply_axes_projection(
    ax: Axes,
    handle: FigureHandle,
    proj: str | None,
    proj_kw: dict[str, Any] | None,
    elev: float | None,
    azim: float | None,
    distance: float | None,
    fov: float | None,
    orthographic: bool | None,
) -> None:
    if proj is None:
        return
    if not isinstance(proj, str):
        raise TypeError(
            f"projection must be a str or sequence of str, got {type(proj).__name__}"
        )
    p = proj.strip().lower()
    kw = dict(proj_kw) if proj_kw is not None else {}
    if p in ("2d", "cartesian", "cartesian2d"):
        return
    if p in ("3d", "threed"):
        ax._is_3d = True
        handle.set_axes_projection_3d(
            ax._id,
            elev=kw.get("elev", elev),
            azim=kw.get("azim", azim),
            distance=kw.get("distance", distance),
            fov=kw.get("fov", fov),
            orthographic=kw.get("orthographic", orthographic),
        )
        return
    if p == "polar":
        handle.set_axes_projection_polar(ax._id)
        return
    if p in ("globe", "globe3d"):
        ax._is_3d = True
        handle.set_axes_projection_globe(
            ax._id,
            elev=kw.get("elev", elev),
            azim=kw.get("azim", azim),
            distance=kw.get("distance", distance),
            show_coastlines=kw.get("show_coastlines", kw.get("coastlines")),
            show_graticules=kw.get("show_graticules", kw.get("graticules")),
            ocean_color=kw.get("ocean_color", kw.get("ocean")),
            land_color=kw.get("land_color", kw.get("land")),
        )
        return
    if p in _GEO_PROJECTION_ALIASES:
        handle.set_axes_projection_geo(
            ax._id,
            projection=p,
            center_lon=kw.get("center_lon", kw.get("lon_0")),
            center_lat=kw.get("center_lat", kw.get("lat_0")),
            show_coastlines=kw.get("show_coastlines", kw.get("coastlines")),
            show_graticules=kw.get("show_graticules", kw.get("graticules")),
            ocean_color=kw.get("ocean_color", kw.get("ocean")),
            land_color=kw.get("land_color", kw.get("land")),
        )
        return
    raise ValueError(
        f"Unknown projection {proj!r}; expected '2d', '3d', 'polar', or one of {available_geo_projections()}"
    )


def subplots(
    nrows: int = 1,
    ncols: int = 1,
    *,
    width_ratios: Sequence[float] | None = None,
    height_ratios: Sequence[float] | None = None,
    refwidth: float | None = None,
    ref_width_in: float | None = None,
    ref_aspect: float | None = None,
    aspect: float | None = None,
    share: bool | str | None = None,
    sharex: bool | str | None = None,
    sharey: bool | str | None = None,
    share_x: bool | str | None = None,
    share_y: bool | str | None = None,
    span: bool | None = None,
    spanx: bool = True,
    spany: bool = True,
    span_x: bool | None = None,
    span_y: bool | None = None,
    figsize: tuple[float, float] | None = None,
    size_in: tuple[float, float] | None = None,
    dpi: float = 150.0,
    theme: str | None = None,
    backend: str | None = None,
    projection: str | Sequence[str | None] | None = None,
    proj_kw: dict[str, Any] | Sequence[dict[str, Any] | None] | None = None,
    subplot_kw: dict[str, Any] | None = None,
    elev: float | None = None,
    azim: float | None = None,
    distance: float | None = None,
    fov: float | None = None,
    orthographic: bool | None = None,
    suptitle: str | None = None,
    abc: bool | str | None = None,
    abc_loc: str | None = None,
) -> tuple[Figure, Axes | AxesGrid]:
    """Create a figure and a grid of subplots with UltraPlot defaults.

    Returns `(fig, ax)` when `nrows == 1` and `ncols == 1`, or `(fig, axs)` (`AxesGrid`) otherwise.
    """
    rw = ref_width_in if ref_width_in is not None else refwidth
    ra = ref_aspect if ref_aspect is not None else aspect
    sx = share_x if share_x is not None else (sharex if sharex is not None else share)
    sy = share_y if share_y is not None else (sharey if sharey is not None else share)
    spx = bool(span_x) if span_x is not None else (bool(span) if span is not None else bool(spanx))
    spy = bool(span_y) if span_y is not None else (bool(span) if span is not None else bool(spany))
    sz = size_in if size_in is not None else figsize

    handle = FigureHandle.subplots(
        nrows=int(nrows),
        ncols=int(ncols),
        width_ratios=[float(v) for v in width_ratios] if width_ratios is not None else None,
        height_ratios=[float(v) for v in height_ratios] if height_ratios is not None else None,
        ref_width_in=float(rw) if rw is not None else None,
        ref_aspect=float(ra) if ra is not None else None,
        share_x=sx,
        share_y=sy,
        span_x=spx,
        span_y=spy,
        size_in=(float(sz[0]), float(sz[1])) if sz is not None else None,
        dpi=float(dpi),
        theme_name=theme,
    )

    fig = Figure(handle, nrows=int(nrows), ncols=int(ncols), backend=backend)

    proj = projection
    if proj is None and subplot_kw is not None:
        proj = subplot_kw.get("projection")
    eff_proj_kw = proj_kw
    if eff_proj_kw is None and subplot_kw is not None:
        extra_kw = {k: v for k, v in subplot_kw.items() if k != "projection"}
        if extra_kw:
            eff_proj_kw = extra_kw

    if proj is not None:
        if isinstance(proj, str):
            kw_single = eff_proj_kw if isinstance(eff_proj_kw, dict) else None
            for ax in fig._axes:
                _apply_axes_projection(
                    ax, handle, proj, kw_single, elev, azim, distance, fov, orthographic
                )
        else:
            proj_list = list(proj)
            if len(proj_list) != len(fig._axes):
                raise ValueError(
                    f"projection sequence length ({len(proj_list)}) != axes count ({len(fig._axes)})"
                )
            if isinstance(eff_proj_kw, Sequence) and not isinstance(eff_proj_kw, (str, bytes)):
                kw_list: list[dict[str, Any] | None] = list(eff_proj_kw)
                if len(kw_list) != len(fig._axes):
                    raise ValueError(
                        f"proj_kw sequence length ({len(kw_list)}) != axes count ({len(fig._axes)})"
                    )
            else:
                kw_single = eff_proj_kw if isinstance(eff_proj_kw, dict) else None
                kw_list = [kw_single] * len(fig._axes)
            for ax, p, kw_item in zip(fig._axes, proj_list, kw_list):
                _apply_axes_projection(
                    ax, handle, p, kw_item, elev, azim, distance, fov, orthographic
                )

    if suptitle is not None:
        handle.set_suptitle(suptitle)
    if abc is not None:
        if abc is True:
            handle.set_abc("a", abc_loc)
        elif abc is False:
            handle.set_abc(None, None)
        else:
            handle.set_abc(str(abc), abc_loc)

    if int(nrows) == 1 and int(ncols) == 1:
        return fig, fig._axes[0]
    assert fig._grid is not None
    return fig, fig._grid


def figure(
    *,
    figsize: tuple[float, float] | None = None,
    size_in: tuple[float, float] | None = None,
    dpi: float = 150.0,
    theme: str | None = None,
    backend: str | None = None,
    suptitle: str | None = None,
) -> Figure:
    """Create a standalone `Figure` (with a 1x1 default canvas)."""
    fig, _ = subplots(
        nrows=1,
        ncols=1,
        figsize=figsize,
        size_in=size_in,
        dpi=dpi,
        theme=theme,
        backend=backend,
        suptitle=suptitle,
    )
    return fig
