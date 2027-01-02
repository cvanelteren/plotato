"""Native RGB/RGBA image and vector SVG overlay helpers for Plotato Axes and Figure."""

from __future__ import annotations

import io
import math
import os
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from ._axes_helpers import (
    Mappable,
    _ArtistHandle,
    _classify_transform,
    _coerce_single_color,
    _coerce_zorder,
)
from ._bridge import axes_bridge
from ._plotato import decode_png_rgba as _decode_png_rgba_rust
from .errors import PlotatoDependencyError, PlotatoFileNotFoundError
from .icons import _try_resolve_icon_name, get_icon_svg

if TYPE_CHECKING:
    from ._typing import ColorLike, TransformLike
    from .axes import Axes
    from .figure import Figure

_ANCHOR_FRACTIONS: dict[str, tuple[float, float]] = {
    "center": (0.5, 0.5),
    "centre": (0.5, 0.5),
    "c": (0.5, 0.5),
    "lower left": (0.0, 0.0),
    "bottom left": (0.0, 0.0),
    "ll": (0.0, 0.0),
    "bl": (0.0, 0.0),
    "sw": (0.0, 0.0),
    "lower right": (1.0, 0.0),
    "bottom right": (1.0, 0.0),
    "lr": (1.0, 0.0),
    "br": (1.0, 0.0),
    "se": (1.0, 0.0),
    "upper left": (0.0, 1.0),
    "top left": (0.0, 1.0),
    "ul": (0.0, 1.0),
    "tl": (0.0, 1.0),
    "nw": (0.0, 1.0),
    "upper right": (1.0, 1.0),
    "top right": (1.0, 1.0),
    "ur": (1.0, 1.0),
    "tr": (1.0, 1.0),
    "ne": (1.0, 1.0),
    "center left": (0.0, 0.5),
    "centre left": (0.0, 0.5),
    "middle left": (0.0, 0.5),
    "left": (0.0, 0.5),
    "cl": (0.0, 0.5),
    "w": (0.0, 0.5),
    "center right": (1.0, 0.5),
    "centre right": (1.0, 0.5),
    "middle right": (1.0, 0.5),
    "right": (1.0, 0.5),
    "cr": (1.0, 0.5),
    "e": (1.0, 0.5),
    "lower center": (0.5, 0.0),
    "lower centre": (0.5, 0.0),
    "bottom center": (0.5, 0.0),
    "bottom": (0.5, 0.0),
    "lc": (0.5, 0.0),
    "bc": (0.5, 0.0),
    "s": (0.5, 0.0),
    "upper center": (0.5, 1.0),
    "upper centre": (0.5, 1.0),
    "top center": (0.5, 1.0),
    "top": (0.5, 1.0),
    "uc": (0.5, 1.0),
    "tc": (0.5, 1.0),
    "n": (0.5, 1.0),
}

_PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def _parse_origin_lower(origin: str, origin_lower: bool | None = None) -> bool:
    if origin_lower is not None:
        return bool(origin_lower)
    if not isinstance(origin, str):
        raise ValueError(f"origin must be 'upper' or 'lower', got {origin!r}")
    norm = origin.strip().lower()
    if norm == "lower":
        return True
    if norm == "upper":
        return False
    raise ValueError(f"Invalid origin {origin!r}; expected 'upper' or 'lower'")


def _parse_anchor_fractions(anchor: str) -> tuple[float, float]:
    norm = " ".join(
        str(anchor).strip().lower().replace("_", " ").replace("-", " ").split()
    )
    if norm not in _ANCHOR_FRACTIONS:
        raise ValueError(
            f"Unknown anchor {anchor!r}; expected 'center', 'lower left', "
            f"'upper right', etc."
        )
    return _ANCHOR_FRACTIONS[norm]


def coerce_rgb_rgba_u8(data: object) -> np.ndarray:
    """Validate and convert an ``(H, W, 3)`` or ``(H, W, 4)`` array into contiguous RGBA8."""
    arr = np.asarray(data)
    if arr.ndim != 3 or arr.shape[2] not in (3, 4):
        raise ValueError(
            f"Expected RGB/RGBA image array of shape (H, W, 3) or (H, W, 4), "
            f"got shape {arr.shape}"
        )
    h, w, ch = arr.shape
    if h == 0 or w == 0:
        raise ValueError(
            f"RGB/RGBA image height and width must be positive, got shape {arr.shape}"
        )
    if arr.dtype == np.uint8:
        u8 = arr
    elif arr.dtype.kind == "f":
        farr = arr.astype(np.float64, copy=False)
        if not np.all(np.isfinite(farr)):
            raise ValueError(
                "RGB/RGBA floating-point image contains NaN or infinite values"
            )
        u8 = np.rint(np.clip(farr, 0.0, 1.0) * 255.0).astype(np.uint8)
    elif arr.dtype.kind in ("i", "u"):
        u8 = np.clip(arr, 0, 255).astype(np.uint8)
    elif arr.dtype == np.bool_:
        u8 = arr.astype(np.uint8) * np.uint8(255)
    else:
        raise ValueError(f"Unsupported RGB/RGBA image dtype {arr.dtype!r}")

    if ch == 4:
        return np.ascontiguousarray(u8, dtype=np.uint8)
    rgba = np.empty((h, w, 4), dtype=np.uint8)
    rgba[:, :, :3] = u8
    rgba[:, :, 3] = 255
    return rgba


def _decode_encoded_image_bytes(raw: bytes) -> np.ndarray:
    if raw.startswith(_PNG_MAGIC):
        h, w, rgba_bytes = _decode_png_rgba_rust(raw)
        return np.frombuffer(rgba_bytes, dtype=np.uint8).reshape((h, w, 4)).copy()
    try:
        from PIL import Image as PilImage
    except ImportError as exc:
        raise PlotatoDependencyError(
            "Decoding non-PNG image formats (JPEG/WebP) requires Pillow "
            "(`pip install pillow`). PNG bytes and NumPy arrays work natively."
        ) from exc
    with PilImage.open(io.BytesIO(raw)) as img:
        return np.ascontiguousarray(np.asarray(img.convert("RGBA"), dtype=np.uint8))


def load_image_source_rgba(source: object) -> np.ndarray:
    """Decode a path, encoded bytes, or NumPy array into contiguous ``(H, W, 4)`` ``uint8``."""
    if isinstance(source, (bytes, bytearray, memoryview)):
        return _decode_encoded_image_bytes(bytes(source))
    if isinstance(source, (str, os.PathLike)):
        path = Path(source)
        if not path.is_file():
            raise PlotatoFileNotFoundError(f"Image file not found: {path}")
        return _decode_encoded_image_bytes(path.read_bytes())
    return coerce_rgb_rgba_u8(source)


def resolve_svg_source(source: str | os.PathLike[str]) -> str:
    """Resolve an SVG source (inline XML, ``.svg`` file path, or icon name) to XML."""
    if isinstance(source, os.PathLike):
        path = Path(source)
        if not path.is_file():
            raise PlotatoFileNotFoundError(f"SVG file not found: {path}")
        return path.read_text(encoding="utf-8")
    raw = str(source)
    stripped = raw.strip()
    if not stripped:
        raise ValueError(
            "SVG source must be a non-empty XML string, path, or icon name"
        )
    if "<svg" in stripped.lower():
        return raw
    candidate = Path(stripped)
    if candidate.is_file():
        return candidate.read_text(encoding="utf-8")
    icon_svg = _try_resolve_icon_name(stripped)
    if icon_svg is not None:
        return icon_svg
    if stripped.lower().endswith(".svg") or "/" in stripped or "\\" in stripped:
        raise PlotatoFileNotFoundError(f"SVG file not found: {stripped}")
    raise KeyError(
        f"SVG source {source!r} is neither inline <svg> markup, an existing file, "
        f"nor a registered icon name (see plotato.list_icons())"
    )


def _resolve_target_axes_and_space(
    ax: Axes,
    transform: TransformLike | None,
) -> tuple[Axes, str]:
    """Return ``(target_ax, space_kind)`` where ``space_kind`` is ``'data'`` or ``'axes_fraction'``."""
    if transform is None:
        return ax, "data"
    tf_kind, tf_target = _classify_transform(
        transform, target_ax=ax, target_fig=ax._figure
    )
    if tf_kind == "figure":
        fig = ax._figure
        if fig is None:
            return ax, "axes_fraction"
        overlay = fig._ensure_figure_overlay_axes()
        return overlay, "axes_fraction"
    if tf_kind == "axes":
        target_ax = tf_target if tf_target is not None else ax
        return target_ax, "axes_fraction"
    if tf_kind == "data":
        target_ax = tf_target if tf_target is not None else ax
        return target_ax, "data"
    if isinstance(transform, str):
        key = transform.strip().lower()
        if key in ("axes", "axes fraction", "axes_fraction", "fraction"):
            return ax, "axes_fraction"
        if key in ("figure", "figure fraction", "figure_fraction"):
            fig = ax._figure
            if fig is not None:
                return fig._ensure_figure_overlay_axes(), "axes_fraction"
            return ax, "axes_fraction"
        if key == "data":
            return ax, "data"
    raise ValueError(
        f"Unsupported transform {transform!r}; expected ax.transData, "
        f"ax.transAxes, or fig.transFigure"
    )


def _resolve_anchored_dims_pt(
    aspect: float,
    size: float | None,
    width: float | None,
    height: float | None,
    default_size: float,
) -> tuple[float, float]:
    if width is not None and height is not None:
        w_pt, h_pt = float(width), float(height)
    elif width is not None:
        w_pt = float(width)
        h_pt = w_pt / aspect
    elif height is not None:
        h_pt = float(height)
        w_pt = h_pt * aspect
    else:
        s_pt = float(size) if size is not None else float(default_size)
        if aspect >= 1.0:
            w_pt, h_pt = s_pt, s_pt / aspect
        else:
            w_pt, h_pt = s_pt * aspect, s_pt
    if not (math.isfinite(w_pt) and math.isfinite(h_pt) and w_pt > 0.0 and h_pt > 0.0):
        raise ValueError(
            f"Overlay size must be finite and positive, got ({w_pt}, {h_pt})"
        )
    return w_pt, h_pt


def _emit_rgba_raster_on_axes(
    ax: Axes,
    rgba: np.ndarray,
    *,
    x: float,
    y: float,
    width: float,
    height: float,
    space: str,
    anchor_x: float = 0.0,
    anchor_y: float = 0.0,
    alpha: float = 1.0,
    interpolation: str = "bilinear",
    rotation: float = 0.0,
    zorder: float | None = None,
    clip_on: bool = True,
    exclude_from_bounds: bool = False,
    tight_bounds: bool = False,
    label: str | None = None,
) -> _ArtistHandle:
    eff_alpha = float(alpha)
    if not math.isfinite(eff_alpha) or not (0.0 <= eff_alpha <= 1.0):
        raise ValueError(f"alpha must be finite and in [0, 1], got {alpha!r}")
    eff_rot = float(rotation)
    if not math.isfinite(eff_rot):
        raise ValueError(f"rotation must be finite, got {rotation!r}")
    z_int = _coerce_zorder(zorder)
    series_idx = int(
        axes_bridge(ax).call_axes(
            "add_display_list_raster",
            float(x),
            float(y),
            float(width),
            float(height),
            np.ascontiguousarray(rgba, dtype=np.uint8),
            space=space,
            anchor_x=float(anchor_x),
            anchor_y=float(anchor_y),
            alpha=eff_alpha,
            interpolation=str(interpolation),
            label=label,
            legend_color=None,
            zorder=z_int,
            rotation_deg=eff_rot,
            clip_on=bool(clip_on),
            exclude_from_bounds=bool(exclude_from_bounds),
            tight_bounds=bool(tight_bounds),
        )
    )
    return _ArtistHandle(
        ax,
        kind="image",
        label=label,
        series_idx=series_idx,
        alpha=eff_alpha,
    )


def _axes_imshow_rgba(
    ax: Axes,
    rgba_raw: object,
    *,
    extent: Sequence[float] | None = None,
    origin: str = "upper",
    origin_lower: bool | None = None,
    interpolation: str = "nearest",
    transform: TransformLike | None = None,
    alpha: float = 1.0,
    label: str | None = None,
    zorder: float | None = None,
    clip_on: bool = True,
    aspect: object = None,
) -> Mappable:
    """Render an ``(H, W, 3)`` RGB or ``(H, W, 4)`` RGBA image via ``ax.imshow()``."""
    rgba = coerce_rgb_rgba_u8(rgba_raw)
    nrows, ncols = int(rgba.shape[0]), int(rgba.shape[1])
    orig_low = _parse_origin_lower(origin, origin_lower)
    if orig_low:
        rgba = np.ascontiguousarray(rgba[::-1, :, :], dtype=np.uint8)

    target_ax, space_kind = _resolve_target_axes_and_space(ax, transform)
    ext = [float(v) for v in extent] if extent is not None else None
    if ext is not None and len(ext) != 4:
        raise ValueError(
            f"extent must have 4 elements (xmin, xmax, ymin, ymax), got {len(ext)}"
        )

    if space_kind == "axes_fraction":
        if ext is None:
            ext = [0.0, 1.0, 0.0, 1.0]
        x0, x1, y0, y1 = ext
        _emit_rgba_raster_on_axes(
            target_ax,
            rgba,
            x=x0,
            y=y0,
            width=x1 - x0,
            height=y1 - y0,
            space="axes_fraction",
            alpha=float(alpha),
            interpolation=interpolation,
            zorder=zorder if zorder is not None else 0,
            clip_on=bool(clip_on),
            exclude_from_bounds=True,
            tight_bounds=False,
            label=label,
        )
    else:
        if not orig_low:
            if ext is None:
                ext = [-0.5, float(ncols) - 0.5, float(nrows) - 0.5, -0.5]
                if not target_ax._user_ylim and not target_ax._user_invert_y:
                    target_ax._invert_y = True
                    axes_bridge(target_ax).format(invert_y=True)
            elif ext[2] > ext[3]:
                if not target_ax._user_ylim and not target_ax._user_invert_y:
                    target_ax._invert_y = True
                    axes_bridge(target_ax).format(invert_y=True)
        elif ext is None:
            ext = [-0.5, float(ncols) - 0.5, -0.5, float(nrows) - 0.5]

        if aspect is not None:
            axes_bridge(target_ax).format(aspect=aspect)
        elif not target_ax._user_aspect and not target_ax._wcs_frame:
            axes_bridge(target_ax).format(aspect=1.0)

        x0, x1, y0, y1 = ext
        _emit_rgba_raster_on_axes(
            target_ax,
            rgba,
            x=x0,
            y=y0,
            width=x1 - x0,
            height=y1 - y0,
            space="data",
            alpha=float(alpha),
            interpolation=interpolation,
            zorder=zorder if zorder is not None else 0,
            clip_on=bool(clip_on),
            exclude_from_bounds=False,
            tight_bounds=True,
            label=label,
        )

    return Mappable(
        colormap="none",
        vmin=0.0,
        vmax=1.0,
        axes_id=target_ax._id,
        cbar_label=label,
        array=rgba,
    )


def _axes_add_image(
    ax: Axes,
    source: object,
    *,
    xy: Sequence[float] | None = None,
    extent: Sequence[float] | None = None,
    size: float | None = None,
    width: float | None = None,
    height: float | None = None,
    anchor: str = "center",
    transform: TransformLike | None = None,
    alpha: float = 1.0,
    rotation: float = 0.0,
    interpolation: str = "bilinear",
    origin: str = "upper",
    zorder: float | None = None,
    clip_on: bool = True,
    label: str | None = None,
) -> _ArtistHandle:
    """Attach an RGB/RGBA image overlay onto ``ax``."""
    if xy is not None and extent is not None:
        raise ValueError("Specify either xy= or extent= for add_image(), not both")

    rgba = load_image_source_rgba(source)
    if _parse_origin_lower(origin):
        rgba = np.ascontiguousarray(rgba[::-1, :, :], dtype=np.uint8)
    nrows, ncols = int(rgba.shape[0]), int(rgba.shape[1])
    aspect = float(ncols) / float(max(1, nrows))

    target_ax, space_kind = _resolve_target_axes_and_space(ax, transform)
    if extent is not None:
        vals = [float(v) for v in extent]
        if len(vals) != 4:
            raise ValueError(
                f"extent must have 4 elements (xmin, xmax, ymin, ymax), got {len(vals)}"
            )
        x0, x1, y0, y1 = vals
        return _emit_rgba_raster_on_axes(
            target_ax,
            rgba,
            x=x0,
            y=y0,
            width=x1 - x0,
            height=y1 - y0,
            space=space_kind,
            alpha=alpha,
            interpolation=interpolation,
            rotation=rotation,
            zorder=zorder,
            clip_on=clip_on,
            exclude_from_bounds=(space_kind != "data"),
            tight_bounds=False,
            label=label,
        )

    anchor_pt = (0.5, 0.5) if xy is None else (float(xy[0]), float(xy[1]))
    w_pt, h_pt = _resolve_anchored_dims_pt(
        aspect, size=size, width=width, height=height, default_size=48.0
    )
    ax_f, ay_f = _parse_anchor_fractions(anchor)
    x_left = -ax_f * w_pt
    y_bottom = -ay_f * h_pt
    offset_space = "points_offset" if space_kind == "data" else "points_offset_axes"
    return _emit_rgba_raster_on_axes(
        target_ax,
        rgba,
        x=x_left,
        y=y_bottom,
        width=w_pt,
        height=h_pt,
        space=offset_space,
        anchor_x=anchor_pt[0],
        anchor_y=anchor_pt[1],
        alpha=alpha,
        interpolation=interpolation,
        rotation=rotation,
        zorder=zorder,
        clip_on=clip_on,
        exclude_from_bounds=True,
        tight_bounds=False,
        label=label,
    )


def _axes_add_svg(
    ax: Axes,
    source: str | os.PathLike[str],
    *,
    xy: Sequence[float] | None = None,
    extent: Sequence[float] | None = None,
    size: float | None = None,
    width: float | None = None,
    height: float | None = None,
    anchor: str = "center",
    color: ColorLike | None = None,
    alpha: float = 1.0,
    rotation: float = 0.0,
    transform: TransformLike | None = None,
    zorder: float | None = None,
    clip_on: bool = True,
    label: str | None = None,
) -> _ArtistHandle:
    """Attach a sanitized true-vector SVG graphic onto ``ax``."""
    if xy is not None and extent is not None:
        raise ValueError("Specify either xy= or extent= for add_svg(), not both")

    svg_xml = resolve_svg_source(source)
    target_ax, space_kind = _resolve_target_axes_and_space(ax, transform)
    tint_color = _coerce_single_color(color) if color is not None else None
    eff_alpha = float(alpha)
    eff_rot = float(rotation)
    z_int = _coerce_zorder(zorder)

    if extent is not None:
        vals = [float(v) for v in extent]
        if len(vals) != 4:
            raise ValueError(
                f"extent must have 4 elements (xmin, xmax, ymin, ymax), got {len(vals)}"
            )
        xmin, xmax, ymin, ymax = vals
        series_idx = int(
            axes_bridge(target_ax).call_axes(
                "add_svg_overlay",
                svg_xml,
                mode="extent",
                x=xmin,
                y=ymin,
                x1=xmax,
                y1=ymax,
                space=space_kind,
                anchor=str(anchor),
                color=tint_color,
                alpha=eff_alpha,
                rotation_deg=eff_rot,
                clip_on=bool(clip_on),
                exclude_from_bounds=(space_kind != "data"),
                reference_size_pt=float(size) if size is not None else 24.0,
                zorder=z_int,
                label=label,
            )
        )
    else:
        anchor_pt = (0.5, 0.5) if xy is None else (float(xy[0]), float(xy[1]))
        eff_size = (
            float(size)
            if size is not None
            else (None if (width is not None or height is not None) else 16.0)
        )
        series_idx = int(
            axes_bridge(target_ax).call_axes(
                "add_svg_overlay",
                svg_xml,
                mode="anchored",
                x=anchor_pt[0],
                y=anchor_pt[1],
                space=space_kind,
                size_pt=eff_size,
                width_pt=float(width) if width is not None else None,
                height_pt=float(height) if height is not None else None,
                anchor=str(anchor),
                color=tint_color,
                alpha=eff_alpha,
                rotation_deg=eff_rot,
                clip_on=bool(clip_on),
                exclude_from_bounds=True,
                zorder=z_int,
                label=label,
            )
        )
    return _ArtistHandle(
        target_ax,
        kind="svg",
        label=label,
        series_idx=series_idx,
        color=tint_color,
        alpha=eff_alpha,
    )


def _axes_add_icon(
    ax: Axes,
    name: str,
    xy: Sequence[float] = (0.5, 0.5),
    *,
    size: float | None = 16.0,
    width: float | None = None,
    height: float | None = None,
    color: ColorLike | None = None,
    alpha: float = 1.0,
    rotation: float = 0.0,
    anchor: str = "center",
    transform: TransformLike | None = None,
    zorder: float | None = None,
    clip_on: bool = True,
    label: str | None = None,
) -> _ArtistHandle:
    """Attach a registered or built-in vector icon onto ``ax``."""
    svg_xml = get_icon_svg(name)
    return _axes_add_svg(
        ax,
        svg_xml,
        xy=xy,
        size=size if (width is None and height is None) else None,
        width=width,
        height=height,
        anchor=anchor,
        color=color,
        alpha=alpha,
        rotation=rotation,
        transform=transform,
        zorder=zorder,
        clip_on=clip_on,
        label=label,
    )


def _figure_add_image(
    fig: Figure,
    source: object,
    *,
    xy: Sequence[float] | None = None,
    extent: Sequence[float] | None = None,
    size: float | None = None,
    width: float | None = None,
    height: float | None = None,
    anchor: str = "center",
    transform: TransformLike | None = None,
    alpha: float = 1.0,
    rotation: float = 0.0,
    interpolation: str = "bilinear",
    origin: str = "upper",
    zorder: float | None = None,
    clip_on: bool = False,
    label: str | None = None,
) -> _ArtistHandle:
    """Attach an RGB/RGBA image overlay onto ``fig`` (default ``fig.transFigure``)."""
    overlay = fig._ensure_figure_overlay_axes()
    eff_tf = fig.transFigure if transform is None else transform
    return _axes_add_image(
        overlay,
        source,
        xy=xy,
        extent=extent,
        size=size,
        width=width,
        height=height,
        anchor=anchor,
        transform=eff_tf,
        alpha=alpha,
        rotation=rotation,
        interpolation=interpolation,
        origin=origin,
        zorder=zorder,
        clip_on=clip_on,
        label=label,
    )


def _figure_add_svg(
    fig: Figure,
    source: str | os.PathLike[str],
    *,
    xy: Sequence[float] | None = None,
    extent: Sequence[float] | None = None,
    size: float | None = None,
    width: float | None = None,
    height: float | None = None,
    anchor: str = "center",
    color: ColorLike | None = None,
    alpha: float = 1.0,
    rotation: float = 0.0,
    transform: TransformLike | None = None,
    zorder: float | None = None,
    clip_on: bool = False,
    label: str | None = None,
) -> _ArtistHandle:
    """Attach a sanitized true-vector SVG graphic onto ``fig`` (default ``fig.transFigure``)."""
    overlay = fig._ensure_figure_overlay_axes()
    eff_tf = fig.transFigure if transform is None else transform
    return _axes_add_svg(
        overlay,
        source,
        xy=xy,
        extent=extent,
        size=size,
        width=width,
        height=height,
        anchor=anchor,
        color=color,
        alpha=alpha,
        rotation=rotation,
        transform=eff_tf,
        zorder=zorder,
        clip_on=clip_on,
        label=label,
    )


def _figure_add_icon(
    fig: Figure,
    name: str,
    xy: Sequence[float] = (0.5, 0.5),
    *,
    size: float | None = 16.0,
    width: float | None = None,
    height: float | None = None,
    color: ColorLike | None = None,
    alpha: float = 1.0,
    rotation: float = 0.0,
    anchor: str = "center",
    transform: TransformLike | None = None,
    zorder: float | None = None,
    clip_on: bool = False,
    label: str | None = None,
) -> _ArtistHandle:
    """Attach a registered or built-in vector icon onto ``fig``."""
    overlay = fig._ensure_figure_overlay_axes()
    eff_tf = fig.transFigure if transform is None else transform
    return _axes_add_icon(
        overlay,
        name,
        xy=xy,
        size=size,
        width=width,
        height=height,
        color=color,
        alpha=alpha,
        rotation=rotation,
        anchor=anchor,
        transform=eff_tf,
        zorder=zorder,
        clip_on=clip_on,
        label=label,
    )
