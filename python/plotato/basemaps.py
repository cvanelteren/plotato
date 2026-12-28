"""Cached slippy web-tile basemaps warped cleanly onto any Plotato `GeoAxes`.

Fetches or loads XYZ web-map tiles (Web Mercator, `EPSG:3857`), stitches them
into a single RGBA mosaic, persists tiles in a local disk cache, and warps the
mosaic onto any Plotato geographic projection via pure-Rust `ax.geo_imshow(...)`.
"""

from __future__ import annotations

import hashlib
import io
import math
import os
import re
import struct
import urllib.request
import zlib
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    from ._typing_protocols import _AxesMixinHost
    from .axes import Axes

import numpy as np

from ._bridge import axes_bridge

_MERCATOR_RADIUS_M = 6378137.0
_MERCATOR_MAX_LAT = 85.0511287798066
_MERCATOR_HALF_CIRC = math.pi * _MERCATOR_RADIUS_M
_TILE_SIZE_PX = 256
_DEFAULT_USER_AGENT = "plotato-basemaps/0.9 (+https://github.com/cvanelteren/plotato)"

BASEMAP_PROVIDERS: dict[str, dict[str, Any]] = {
    "osm": {
        "url": "https://tile.openstreetmap.org/{z}/{x}/{y}.png",
        "attribution": "(c) OpenStreetMap contributors",
        "max_zoom": 19,
    },
    "carto_positron": {
        "url": "https://a.basemaps.cartocdn.com/light_all/{z}/{x}/{y}.png",
        "attribution": "(c) OpenStreetMap contributors, (c) CARTO",
        "max_zoom": 20,
    },
    "carto_dark": {
        "url": "https://a.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}.png",
        "attribution": "(c) OpenStreetMap contributors, (c) CARTO",
        "max_zoom": 20,
    },
    "carto_voyager": {
        "url": "https://a.basemaps.cartocdn.com/rastertiles/voyager/{z}/{x}/{y}.png",
        "attribution": "(c) OpenStreetMap contributors, (c) CARTO",
        "max_zoom": 20,
    },
    "esri_imagery": {
        "url": "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
        "attribution": "Tiles (c) Esri",
        "max_zoom": 18,
    },
    "esri_topo": {
        "url": "https://server.arcgisonline.com/ArcGIS/rest/services/World_Topo_Map/MapServer/tile/{z}/{y}/{x}",
        "attribution": "Tiles (c) Esri",
        "max_zoom": 18,
    },
    "opentopomap": {
        "url": "https://a.tile.opentopomap.org/{z}/{x}/{y}.png",
        "attribution": "Map data: (c) OpenStreetMap contributors, SRTM | Style: (c) OpenTopoMap",
        "max_zoom": 17,
    },
}


def available_basemap_providers() -> list[str]:
    """Return sorted names of built-in slippy web-tile basemap providers.

    Returns
    -------
    list[str]
        Sorted provider identifiers accepted by `ax.add_basemap(provider=...)`.

    Examples
    --------
    >>> import io
    >>> import numpy as np
    >>> from PIL import Image
    >>> import plotato as plt
    >>> providers = plt.available_basemap_providers()
    >>> fig, ax = plt.subplots(proj="merc")
    >>> ax.format(lonlim=(-5.0, 10.0), latlim=(45.0, 54.0), coast=True)
    >>> chosen = "carto_positron" if "carto_positron" in providers else providers[0]
    """
    return sorted(BASEMAP_PROVIDERS.keys())


def _lonlat_to_tile_xy(lon_deg: float, lat_deg: float, zoom: int) -> tuple[int, int]:
    n = 1 << int(zoom)
    lat_r = math.radians(
        max(-_MERCATOR_MAX_LAT, min(_MERCATOR_MAX_LAT, float(lat_deg)))
    )
    x_f = (float(lon_deg) + 180.0) / 360.0 * n
    y_f = (1.0 - math.log(math.tan(lat_r) + 1.0 / math.cos(lat_r)) / math.pi) * 0.5 * n
    return max(0, min(n - 1, math.floor(x_f))), max(0, min(n - 1, math.floor(y_f)))


def _tile_bounds_mercator(
    zoom: int, x: int, y: int
) -> tuple[float, float, float, float]:
    tile_span = (2.0 * _MERCATOR_HALF_CIRC) / float(1 << int(zoom))
    x_min = -_MERCATOR_HALF_CIRC + float(x) * tile_span
    y_max = _MERCATOR_HALF_CIRC - float(y) * tile_span
    return x_min, x_min + tile_span, y_max - tile_span, y_max


def _select_basemap_zoom(
    lonlim: tuple[float, float],
    latlim: tuple[float, float],
    *,
    target_px: int = 768,
    min_zoom: int = 0,
    max_zoom: int = 18,
    max_tiles: int = 64,
) -> int:
    lon_lo, lon_hi = sorted((float(lonlim[0]), float(lonlim[1])))
    lat_lo = max(
        -_MERCATOR_MAX_LAT,
        min(_MERCATOR_MAX_LAT, min(float(latlim[0]), float(latlim[1]))),
    )
    lat_hi = max(
        -_MERCATOR_MAX_LAT,
        min(_MERCATOR_MAX_LAT, max(float(latlim[0]), float(latlim[1]))),
    )
    ideal = math.log2(
        max(
            float(target_px) / _TILE_SIZE_PX * (360.0 / max(lon_hi - lon_lo, 1e-4)), 1.0
        )
    )
    z = max(int(min_zoom), min(int(max_zoom), round(ideal)))
    while z > int(min_zoom):
        x0, y0 = _lonlat_to_tile_xy(lon_lo, lat_hi, z)
        x1, y1 = _lonlat_to_tile_xy(lon_hi - 1e-9, lat_lo + 1e-9, z)
        if (abs(x1 - x0) + 1) * (abs(y1 - y0) + 1) <= int(max_tiles):
            break
        z -= 1
    return z


def _resolve_provider(provider: str) -> tuple[str, str, str, int]:
    key = str(provider).strip()
    low = key.lower()
    if low in BASEMAP_PROVIDERS:
        spec = BASEMAP_PROVIDERS[low]
        return low, str(spec["url"]), str(spec["attribution"]), int(spec["max_zoom"])
    if "{z}" in key and "{x}" in key and "{y}" in key:
        digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:12]
        safe = re.sub(r"[^a-zA-Z0-9_-]+", "_", low)[:24].strip("_") or "custom"
        return f"custom_{safe}_{digest}", key, "Custom basemap tiles", 19
    raise ValueError(
        f"Unknown basemap provider {provider!r}; expected one of "
        f"{available_basemap_providers()} or a URL template containing '{{z}}', '{{x}}', and '{{y}}'"
    )


def _resolve_cache_dir(cache_dir: str | os.PathLike[str] | None) -> Path:
    if cache_dir is not None:
        return Path(cache_dir).expanduser()
    env_dir = os.environ.get("PLOTATO_TILE_CACHE_DIR")
    return (
        Path(env_dir).expanduser()
        if env_dir
        else (Path.home() / ".cache" / "plotato" / "tiles")
    )


def _decode_png_stdlib(raw: bytes) -> np.ndarray:
    """Pure-stdlib 8-bit PNG decoder fallback when Pillow is unavailable."""
    if not raw.startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError(
            "Tile bytes are not a valid PNG image and Pillow is not installed"
        )
    pos, width, height, bpp, idat = 8, 0, 0, 4, []
    ch_map = {0: 1, 2: 3, 4: 2, 6: 4}
    while pos + 8 <= len(raw):
        length, ctype = struct.unpack(">I4s", raw[pos : pos + 8])
        cdata = raw[pos + 8 : pos + 8 + length]
        pos += 12 + length
        if ctype == b"IHDR":
            width, height, depth, ctype_id, _, _, interlace = struct.unpack(
                ">IIBBBBB", cdata
            )
            if depth != 8 or interlace != 0 or ctype_id not in ch_map:
                raise ValueError(
                    "Stdlib PNG fallback supports non-interlaced 8-bit PNGs only"
                )
            bpp = ch_map[ctype_id]
        elif ctype == b"IDAT":
            idat.append(cdata)
        elif ctype == b"IEND":
            break
    stride = width * bpp
    decomp = zlib.decompress(b"".join(idat))
    out = bytearray(height * stride)
    src = 0
    for row in range(height):
        filt, src, row_off = decomp[src], src + 1, row * stride
        for i in range(stride):
            x = decomp[src + i]
            a = out[row_off + i - bpp] if i >= bpp else 0
            b = out[row_off - stride + i] if row > 0 else 0
            c = out[row_off - stride + i - bpp] if (row > 0 and i >= bpp) else 0
            if filt == 0:
                val = x
            elif filt == 1:
                val = (x + a) & 0xFF
            elif filt == 2:
                val = (x + b) & 0xFF
            elif filt == 3:
                val = (x + ((a + b) >> 1)) & 0xFF
            elif filt == 4:
                p = a + b - c
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                val = (
                    x + (a if (pa <= pb and pa <= pc) else (b if pb <= pc else c))
                ) & 0xFF
            else:
                raise ValueError(f"Unknown PNG filter {filt}")
            out[row_off + i] = val
        src += stride
    arr = np.frombuffer(bytes(out), dtype=np.uint8).reshape((height, width, bpp))
    rgba = np.empty((height, width, 4), dtype=np.uint8)
    if bpp == 4:
        rgba[:] = arr
    elif bpp == 3:
        rgba[:, :, :3], rgba[:, :, 3] = arr, 255
    else:
        rgba[:, :, 0] = rgba[:, :, 1] = rgba[:, :, 2] = arr[:, :, 0]
        rgba[:, :, 3] = arr[:, :, 1] if bpp == 2 else 255
    return rgba


def _decode_tile_rgba(raw: bytes | np.ndarray) -> np.ndarray:
    if isinstance(raw, np.ndarray):
        arr = np.asarray(raw, dtype=np.uint8)
        if arr.ndim == 3 and arr.shape[2] == 4:
            return np.ascontiguousarray(arr)
        if arr.ndim == 3 and arr.shape[2] == 3:
            out = np.empty((arr.shape[0], arr.shape[1], 4), dtype=np.uint8)
            out[:, :, :3], out[:, :, 3] = arr, 255
            return out
        raise ValueError(f"Tile ndarray must have shape (H, W, 3|4), got {arr.shape}")
    try:
        from PIL import Image

        with Image.open(io.BytesIO(raw)) as img:
            return np.asarray(img.convert("RGBA"), dtype=np.uint8)
    except ImportError:
        return _decode_png_stdlib(raw)


def _default_http_fetcher(url: str, *, timeout: float, user_agent: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": user_agent})
    with urllib.request.urlopen(req, timeout=float(timeout)) as resp:
        return bytes(resp.read())


def _infer_axes_lonlat_extent(
    ax: Axes | _AxesMixinHost,
    extent: tuple[float, float, float, float] | None,
) -> tuple[tuple[float, float], tuple[float, float]]:
    if extent is not None:
        if len(extent) != 4:
            raise ValueError(
                f"extent must be (lon_min, lon_max, lat_min, lat_max), got {len(extent)}"
            )
        return (
            (
                min(float(extent[0]), float(extent[1])),
                max(float(extent[0]), float(extent[1])),
            ),
            (
                min(float(extent[2]), float(extent[3])),
                max(float(extent[2]), float(extent[3])),
            ),
        )
    _, lonlim, latlim = ax._geo_projection_info()
    lp = lonlim if lonlim is not None else (-180.0, 180.0)
    bp = latlim if latlim is not None else (-_MERCATOR_MAX_LAT, _MERCATOR_MAX_LAT)
    return (min(float(lp[0]), float(lp[1])), max(float(lp[0]), float(lp[1]))), (
        min(float(bp[0]), float(bp[1])),
        max(float(bp[0]), float(bp[1])),
    )


def add_basemap(
    ax: Axes,
    provider: str = "osm",
    *,
    zoom: int | str = "auto",
    extent: tuple[float, float, float, float] | None = None,
    target_px: int = 768,
    max_tiles: int = 64,
    cache_dir: str | os.PathLike[str] | None = None,
    use_cache: bool = True,
    tile_fetcher: Callable[[int, int, int, str], bytes] | None = None,
    timeout: float = 10.0,
    user_agent: str = _DEFAULT_USER_AGENT,
    out_shape: tuple[int, int] = (384, 512),
    interpolation: str = "bilinear",
    alpha: float = 1.0,
    zorder: int | None = 0,
    attribution: bool | str = True,
    attribution_kw: Mapping[str, Any] | None = None,
) -> Any:
    """Fetch, cache, stitch, and warp a slippy web-tile basemap onto a `GeoAxes`.

    Resolves the geographic extent from `ax` (or explicit `extent`), chooses an
    XYZ zoom level (`zoom="auto"` or explicit integer), retrieves tiles through a
    persistent local disk cache (`~/.cache/plotato/tiles` or `PLOTATO_TILE_CACHE_DIR`),
    stitches them into a single Web Mercator (`EPSG:3857`) RGBA mosaic, and warps
    the mosaic onto `ax`'s target CRS via Plotato's pure-Rust `ax.geo_imshow`.

    Parameters
    ----------
    ax : Axes
        Target Plotato `GeoAxes` (switched to `"merc"` automatically if not geo).
    provider : str, default "osm"
        Built-in provider (`"osm"`, `"carto_positron"`, `"carto_dark"`,
        `"carto_voyager"`, `"esri_imagery"`, `"esri_topo"`, `"opentopomap"`) or
        a custom URL template containing `{z}`, `{x}`, and `{y}`.
    zoom : int or "auto", default "auto"
        Slippy tile zoom level or `"auto"` to match `target_px` within `max_tiles`.
    extent : tuple[float, float, float, float], optional
        Geographic bounds `(lon_min, lon_max, lat_min, lat_max)` in WGS84 degrees.
    target_px : int, default 768
        Target horizontal mosaic width in pixels when `zoom="auto"`.
    max_tiles : int, default 64
        Maximum tiles fetched per call when `zoom="auto"`.
    cache_dir : str or os.PathLike, optional
        Override directory for persistent tile caching.
    use_cache : bool, default True
        Read and write tiles in `cache_dir` so repeated renders avoid network I/O.
    tile_fetcher : Callable[[int, int, int, str], bytes], optional
        Custom callable `(z, x, y, url) -> image_bytes` invoked on cache misses
        for offline pipelines and deterministic zero-network testing.
    timeout : float, default 10.0
        HTTP request timeout in seconds for the default network fetcher.
    user_agent : str, optional
        HTTP `User-Agent` header sent by the default tile fetcher.
    out_shape : tuple[int, int], default (384, 512)
        Projected output raster resolution `(out_rows, out_cols)`.
    interpolation : {"bilinear", "nearest"}, default "bilinear"
        Resampling kernel for pure-Rust `EPSG:3857` -> target CRS warping.
    alpha : float, default 1.0
        Global basemap opacity in `[0, 1]`.
    zorder : int, optional
        Drawing layer order (defaults to `0`).
    attribution : bool or str, default True
        Draw provider attribution (`True`), custom string, or suppress (`False`).
    attribution_kw : Mapping[str, Any], optional
        Optional style overrides forwarded to `ax.text(...)` for attribution.

    Returns
    -------
    Mappable
        Mappable handle from `ax.geo_imshow(...)` with a `.basemap_info` dict
        containing `"provider"`, `"zoom"`, `"n_tiles"`, `"cache_hits"`,
        `"cache_misses"`, `"extent_lonlat"`, `"extent_mercator"`, and `"attribution"`.

    Examples
    --------
    >>> import io
    >>> import numpy as np
    >>> from PIL import Image
    >>> import plotato as plt
    >>> def synthetic_tile(z: int, x: int, y: int, url: str) -> bytes:
    ...     arr = np.full((64, 64, 4), [226, 232, 240, 255], dtype=np.uint8)
    ...     buf = io.BytesIO()
    ...     Image.fromarray(arr).save(buf, format="PNG")
    ...     return buf.getvalue()
    >>> fig, ax = plt.subplots(proj="merc")
    >>> ax.format(lonlim=(-5.0, 10.0), latlim=(45.0, 54.0), coast=True)
    >>> m = ax.add_basemap("carto_positron", zoom=4, tile_fetcher=synthetic_tile, use_cache=False)
    """
    if not ax._is_geo_projection():
        axes_bridge(ax).set_projection_geo("merc")
        if extent is not None:
            ax.format(lonlim=(extent[0], extent[1]), latlim=(extent[2], extent[3]))

    provider_slug, url_template, default_attr, provider_max_z = _resolve_provider(
        provider
    )
    lonlim, latlim = _infer_axes_lonlat_extent(ax, extent)
    lat_lo = max(-_MERCATOR_MAX_LAT, min(_MERCATOR_MAX_LAT, latlim[0]))
    lat_hi = max(-_MERCATOR_MAX_LAT, min(_MERCATOR_MAX_LAT, latlim[1]))
    lon_lo = max(-180.0, min(180.0, lonlim[0]))
    lon_hi = max(-180.0, min(180.0, lonlim[1]))
    if lon_hi <= lon_lo or lat_hi <= lat_lo:
        raise ValueError(
            f"Invalid geographic extent for add_basemap: lonlim={lonlim}, latlim={latlim}"
        )

    if isinstance(zoom, str):
        if zoom.strip().lower() != "auto":
            raise ValueError(f"zoom must be an integer or 'auto', got {zoom!r}")
        eff_zoom = _select_basemap_zoom(
            (lon_lo, lon_hi),
            (lat_lo, lat_hi),
            target_px=int(target_px),
            max_zoom=provider_max_z,
            max_tiles=int(max_tiles),
        )
    else:
        eff_zoom = max(0, min(provider_max_z, int(zoom)))

    tx_min, ty_min = _lonlat_to_tile_xy(lon_lo, lat_hi, eff_zoom)
    tx_max, ty_max = _lonlat_to_tile_xy(lon_hi - 1e-9, lat_lo + 1e-9, eff_zoom)
    tx_min, tx_max = min(tx_min, tx_max), max(tx_min, tx_max)
    ty_min, ty_max = min(ty_min, ty_max), max(ty_min, ty_max)
    n_cols, n_rows = tx_max - tx_min + 1, ty_max - ty_min + 1
    n_tiles = n_cols * n_rows
    if n_tiles > max(int(max_tiles), 256):
        raise ValueError(
            f"Requested basemap requires {n_tiles} tiles at zoom={eff_zoom}; lower 'zoom' or narrow 'extent'"
        )

    cache_root = _resolve_cache_dir(cache_dir) if use_cache else None
    cache_hits = cache_misses = tile_h = tile_w = 0
    tiles_rgba: list[list[np.ndarray]] = []
    for ty in range(ty_min, ty_max + 1):
        row_imgs: list[np.ndarray] = []
        for tx in range(tx_min, tx_max + 1):
            url = url_template.format(z=eff_zoom, x=tx, y=ty)
            raw_bytes: bytes | np.ndarray | None = None
            cache_file = (
                cache_root / provider_slug / str(eff_zoom) / str(tx) / f"{ty}.tile"
                if cache_root is not None
                else None
            )
            if cache_file is not None and cache_file.is_file():
                raw_bytes = cache_file.read_bytes()
                cache_hits += 1
            else:
                cache_misses += 1
                raw_bytes = (
                    tile_fetcher(eff_zoom, tx, ty, url)
                    if tile_fetcher is not None
                    else _default_http_fetcher(
                        url, timeout=timeout, user_agent=user_agent
                    )
                )
                if cache_file is not None and isinstance(raw_bytes, (bytes, bytearray)):
                    cache_file.parent.mkdir(parents=True, exist_ok=True)
                    tmp_path = cache_file.with_suffix(".tile.tmp")
                    tmp_path.write_bytes(bytes(raw_bytes))
                    os.replace(tmp_path, cache_file)
            tile_arr = _decode_tile_rgba(raw_bytes)
            if tile_h == 0:
                tile_h, tile_w = int(tile_arr.shape[0]), int(tile_arr.shape[1])
            elif tile_arr.shape[0] != tile_h or tile_arr.shape[1] != tile_w:
                ry = np.linspace(0, tile_arr.shape[0] - 1, tile_h).round().astype(int)
                rx = np.linspace(0, tile_arr.shape[1] - 1, tile_w).round().astype(int)
                tile_arr = tile_arr[np.ix_(ry, rx)]
            row_imgs.append(tile_arr)
        tiles_rgba.append(row_imgs)

    mosaic = np.empty((n_rows * tile_h, n_cols * tile_w, 4), dtype=np.uint8)
    for r_idx, row_imgs in enumerate(tiles_rgba):
        for c_idx, tile_arr in enumerate(row_imgs):
            mosaic[
                r_idx * tile_h : (r_idx + 1) * tile_h,
                c_idx * tile_w : (c_idx + 1) * tile_w,
            ] = tile_arr

    x_min_m, _, _, y_max_m = _tile_bounds_mercator(eff_zoom, tx_min, ty_min)
    _, x_max_m, y_min_m, _ = _tile_bounds_mercator(eff_zoom, tx_max, ty_max)
    mappable = ax.geo_imshow(
        mosaic,
        extent=(x_min_m, x_max_m, y_min_m, y_max_m),
        crs="EPSG:3857",
        origin="upper",
        out_shape=out_shape,
        interpolation=interpolation,
        alpha=float(alpha),
        zorder=zorder,
    )

    attr_text = (
        default_attr
        if attribution is True
        else (
            attribution.strip()
            if isinstance(attribution, str) and attribution.strip()
            else None
        )
    )
    if attr_text:
        text_kw: dict[str, Any] = {
            "transform": "axes",
            "ha": "right",
            "va": "bottom",
            "fontsize": 6.5,
            "color": "#334155",
            "bbox": {
                "facecolor": "#FFFFFF",
                "alpha": 0.78,
                "edgecolor": "none",
                "pad": 1.2,
            },
        }
        if attribution_kw is not None:
            text_kw.update(attribution_kw)
        ax.text(0.99, 0.015, attr_text, **text_kw)

    mappable.basemap_info = {
        "provider": provider_slug,
        "zoom": eff_zoom,
        "n_tiles": n_tiles,
        "cache_hits": cache_hits,
        "cache_misses": cache_misses,
        "extent_lonlat": (lon_lo, lon_hi, lat_lo, lat_hi),
        "extent_mercator": (x_min_m, x_max_m, y_min_m, y_max_m),
        "attribution": attr_text,
    }
    return mappable


__all__ = ["BASEMAP_PROVIDERS", "add_basemap", "available_basemap_providers"]
