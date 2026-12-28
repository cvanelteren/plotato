"""Pure-Python and native Rust GeoTIFF loading helpers."""

from __future__ import annotations

import logging
import math
import os
import struct
from pathlib import Path
from typing import Any


import numpy as np

from ._geo_io_crs import _is_geographic_crs, parse_builtin_crs
from ._geo_io_metadata import (
    _affine_corners_extent,
    _as_list,
    _extract_geotiff_meta_from_tags,
    _read_tiff_ifd_tags,
)
from ._geo_io_warp import _get_pyproj_transformer

_LOGGER = logging.getLogger("plotato")


def _load_geotiff_pure_python(
    path: Path, *, band: int | None = None, allow_projected: bool = False
) -> tuple[np.ndarray, tuple[float, float, float, float], dict[str, Any]]:
    raw = path.read_bytes()
    # Route BigTIFF (version 43) directly to Plotato's pure-Rust GeoTIFF decoder
    if len(raw) >= 4 and raw[:2] in (b"II", b"MM"):
        endian_probe = "<" if raw[:2] == b"II" else ">"
        if struct.unpack_from(f"{endian_probe}H", raw, 2)[0] == 43:
            return load_geotiff_rust(path, band=band, allow_projected=allow_projected)
    tags = _read_tiff_ifd_tags(raw)
    endian = str(tags["_endian"])
    width = int(tags.get(256, 0))
    height = int(tags.get(257, 0))
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid GeoTIFF dimensions {width}x{height} in {path}")

    compression = int(tags.get(259, 1))
    predictor = int(tags.get(317, 1))
    samples_per_pixel = int(tags.get(277, 1))
    planar_config = int(tags.get(284, 1))
    bits_list = [int(b) for b in _as_list(tags.get(258, 8))]
    bps = bits_list[0] if bits_list else 8
    sf_list = [int(s) for s in _as_list(tags.get(339, 1))]
    sample_format = sf_list[0] if sf_list else 1  # 1=uint, 2=int, 3=float
    has_tiles = 324 in tags or 322 in tags

    extent, crs, nodata, is_geographic, flip_x, flip_y, affine, is_rotated = (
        _extract_geotiff_meta_from_tags(tags, width, height)
    )
    builtin_crs = parse_builtin_crs(crs) if crs is not None else "EPSG:4326"
    if not is_geographic and builtin_crs == "EPSG:4326":
        builtin_crs = None
    needs_pyproj = False
    if not is_geographic and builtin_crs is None:
        needs_pyproj = True
        if not allow_projected:
            _get_pyproj_transformer(crs, "EPSG:4326", context=f"GeoTIFF `{path}`")
    meta = {
        "crs": crs,
        "source_crs": builtin_crs,
        "affine": affine,
        "is_rotated": is_rotated,
        "needs_pyproj": needs_pyproj,
        "nodata": nodata,
        "reader": "pure_python",
        "is_geographic": is_geographic,
    }

    if compression == 1 and not has_tiles and planar_config == 1 and predictor == 1:
        dtype_map: dict[tuple[int, int], str] = {
            (1, 8): "u1",
            (1, 16): "u2",
            (1, 32): "u4",
            (2, 8): "i1",
            (2, 16): "i2",
            (2, 32): "i4",
            (3, 32): "f4",
            (3, 64): "f8",
        }
        dt_code = dtype_map.get((sample_format, bps))
        if dt_code is None:
            raise ImportError(
                f"Unsupported GeoTIFF pixel format (sample_format={sample_format}, "
                f"bits={bps}) in {path}; install `rasterio` to read this file."
            )
        dtype = np.dtype(f"{endian}{dt_code}")
        strip_offsets = [int(o) for o in _as_list(tags.get(273))]
        strip_counts = [int(c) for c in _as_list(tags.get(279))]
        if not strip_offsets or len(strip_offsets) != len(strip_counts):
            raise ValueError(
                f"Missing or malformed TIFF StripOffsets/StripByteCounts in {path}"
            )
        buf = bytearray()
        for off, cnt in zip(strip_offsets, strip_counts):
            if off < 0 or cnt < 0 or off + cnt > len(raw):
                raise ValueError(
                    f"Truncated TIFF strip data in {path}: offset={off}, count={cnt}, "
                    f"file_len={len(raw)}"
                )
            buf.extend(raw[off : off + cnt])
        expected_elems = height * width * samples_per_pixel
        expected_bytes = expected_elems * dtype.itemsize
        if len(buf) < expected_bytes:
            raise ValueError(
                f"Truncated TIFF pixel data in {path}: got {len(buf)} bytes, "
                f"expected {expected_bytes}"
            )
        arr = np.frombuffer(buf, dtype=dtype, count=expected_elems)
        if samples_per_pixel == 1:
            arr = arr.reshape((height, width)).astype(np.float64)
        else:
            arr = arr.reshape((height, width, samples_per_pixel))
            if band is not None:
                arr = arr[:, :, int(band) - 1].astype(np.float64)
            elif samples_per_pixel in (3, 4) and dtype == np.uint8:
                arr = np.ascontiguousarray(arr)
            else:
                arr = arr[:, :, 0].astype(np.float64)
        if flip_x:
            arr = arr[:, ::-1, ...] if arr.ndim == 3 else arr[:, ::-1]
        if flip_y:
            arr = arr[::-1, :, ...] if arr.ndim == 3 else arr[::-1, :]
        return np.ascontiguousarray(arr), extent, meta

    # Pure-Rust GeoTIFF decoder for LZW, Deflate, PackBits, tiled, or Predictor=2/3 rasters
    if compression in (1, 5, 8, 32773, 32946):
        try:
            from . import _plotato

            rust_res = _plotato.read_geotiff_rust(
                str(path), band=int(band) if band is not None else None
            )
            arr_r = np.ascontiguousarray(rust_res["data"])
            meta["reader"] = "rust_geotiff"
            meta["compression"] = int(rust_res["compression"])
            return arr_r, extent, meta
        except (
            ImportError,
            AttributeError,
            KeyError,
            OSError,
            RuntimeError,
            TypeError,
            ValueError,
        ) as exc:
            _LOGGER.debug(
                "Native Rust GeoTIFF reader failed for %s; falling back to Pillow: %s",
                path,
                exc,
            )

    # Fallback to Pillow for compressed standard RGB / grayscale GeoTIFFs
    try:
        from PIL import Image as PilImage

        with PilImage.open(path) as im:
            arr = np.asarray(im)
        if arr.ndim == 3 and band is not None:
            arr = arr[:, :, int(band) - 1].astype(np.float64)
        elif arr.ndim == 2:
            arr = arr.astype(np.float64)
        if flip_x:
            arr = arr[:, ::-1, ...] if arr.ndim == 3 else arr[:, ::-1]
        if flip_y:
            arr = arr[::-1, :, ...] if arr.ndim == 3 else arr[::-1, :]
        meta["reader"] = "pillow+geotiff_tags"
        return np.ascontiguousarray(arr), extent, meta
    except (ImportError, OSError, RuntimeError, TypeError, ValueError) as exc:
        raise ImportError(
            f"GeoTIFF `{path}` uses compression={compression} / tiled={has_tiles} which "
            f"requires `rasterio` (`pip install rasterio`). Underlying error: {exc}"
        ) from exc


def load_geotiff_rust(
    path: str | os.PathLike[str],
    *,
    band: int | None = None,
    allow_projected: bool = False,
) -> tuple[np.ndarray, tuple[float, float, float, float], dict[str, object]]:
    """Load an uncompressed or Deflate-compressed GeoTIFF directly in pure Rust.

    Parameters
    ----------
    path : str or os.PathLike
        Path to the GeoTIFF (``.tif`` / ``.tiff``) file on disk.
    band : int, optional
        1-based band index to extract from multi-band rasters (auto-selects single band
        or RGB/RGBA composite when ``None``).
    allow_projected : bool, default False
        When ``True``, skip ``pyproj`` validation for exotic projected CRSs outside
        Plotato's built-in pure-Rust CRS set.

    Returns
    -------
    tuple of (numpy.ndarray, tuple of 4 float, dict)
        Three-tuple ``(array, (xmin, xmax, ymin, ymax), metadata)`` with CRS, affine,
        and nodata details.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"GeoTIFF file not found: {p}")
    from . import _plotato

    rust_res = _plotato.read_geotiff_rust(
        str(p), band=int(band) if band is not None else None
    )
    crs_r = rust_res["crs"]
    is_geo_r = bool(rust_res["is_geographic"])
    builtin_r = rust_res["source_crs"]
    if not is_geo_r and builtin_r == "EPSG:4326":
        builtin_r = None
    needs_pyproj_r = False
    if not is_geo_r and builtin_r is None:
        needs_pyproj_r = True
        if not allow_projected:
            _get_pyproj_transformer(crs_r, "EPSG:4326", context=f"GeoTIFF `{p}`")
    arr_r = np.ascontiguousarray(rust_res["data"])
    ext_r = tuple(float(v) for v in rust_res["extent"])
    return (
        arr_r,
        (ext_r[0], ext_r[1], ext_r[2], ext_r[3]),
        {
            "crs": crs_r,
            "source_crs": builtin_r,
            "affine": rust_res["affine"],
            "is_rotated": bool(rust_res["is_rotated"]),
            "needs_pyproj": needs_pyproj_r,
            "nodata": rust_res["nodata"],
            "reader": "rust_geotiff",
            "compression": int(rust_res["compression"]),
            "is_geographic": is_geo_r,
        },
    )


def load_geotiff(
    path: str | os.PathLike[str],
    *,
    band: int | None = None,
    prefer_rasterio: bool = True,
    prefer_rust: bool = False,
    allow_projected: bool = False,
) -> tuple[np.ndarray, tuple[float, float, float, float], dict[str, Any]]:
    """Load a GeoTIFF file into ``(array, extent, metadata)``.

    Uses ``rasterio`` when available (and ``prefer_rasterio=True``), or Plotato's
    pure-Rust GeoTIFF reader (when ``prefer_rust=True`` or for Deflate/tiled TIFFs),
    or the pure-Python TIFF/GeoTIFF tag reader for uncompressed TIFFs.

    Parameters
    ----------
    path : str or os.PathLike
        Path to the GeoTIFF file on disk.
    band : int, optional
        1-based raster band index to read (reads band 1 or RGB/RGBA automatically if ``None``).
    prefer_rasterio : bool, default True
        Use ``rasterio`` when installed before falling back to Plotato's built-in readers.
    prefer_rust : bool, default False
        Route directly to Plotato's zero-dependency pure-Rust GeoTIFF decoder.
    allow_projected : bool, default False
        When ``True``, allow returning rasters in exotic projected CRSs without requiring ``pyproj``.

    Returns
    -------
    tuple of (numpy.ndarray, tuple of 4 float, dict)
        Three-tuple ``(array, (xmin, xmax, ymin, ymax), metadata)`` containing the
        oriented raster array, spatial extent, CRS, affine transform, and nodata value.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"GeoTIFF file not found: {p}")

    if prefer_rust:
        return load_geotiff_rust(p, band=band, allow_projected=allow_projected)

    if prefer_rasterio:
        try:
            import rasterio

            with rasterio.open(p) as src:
                tf = src.transform
                tf_a = float(tf.a)
                tf_b = float(tf.b)
                tf_c = float(getattr(tf, "c", 0.0))
                tf_d = float(tf.d)
                tf_e = float(tf.e)
                tf_f = float(getattr(tf, "f", 0.0))
                is_rotated = abs(tf_b) > 1e-12 or abs(tf_d) > 1e-12
                det = tf_a * tf_e - tf_b * tf_d
                if not math.isfinite(det) or abs(det) <= 1e-24:
                    raise ValueError(
                        f"Degenerate GeoTIFF affine transform in `{p}`: "
                        f"(a={tf_a}, b={tf_b}, d={tf_d}, e={tf_e})"
                    )
                crs_obj = src.crs
                crs = str(crs_obj) if crs_obj is not None else None
                is_geo = _is_geographic_crs(crs_obj)
                builtin_crs = (
                    parse_builtin_crs(crs_obj) if crs_obj is not None else "EPSG:4326"
                )
                needs_pyproj = False
                if not is_geo and builtin_crs is None:
                    needs_pyproj = True
                    if not allow_projected:
                        _get_pyproj_transformer(
                            crs_obj, "EPSG:4326", context=f"GeoTIFF `{p}`"
                        )
                bounds = src.bounds
                nodata = (
                    float(src.nodata)
                    if src.nodata is not None and math.isfinite(float(src.nodata))
                    else None
                )
                if band is not None:
                    arr = src.read(int(band)).astype(np.float64)
                elif src.count == 1:
                    arr = src.read(1).astype(np.float64)
                elif src.count in (3, 4) and src.dtypes[0] == "uint8":
                    arr = np.transpose(
                        src.read([1, 2, 3] if src.count == 3 else [1, 2, 3, 4]),
                        (1, 2, 0),
                    )
                    arr = np.ascontiguousarray(arr)
                else:
                    arr = src.read(1).astype(np.float64)

                if is_rotated:
                    affine: list[float] | None = [
                        tf_c,
                        tf_a,
                        tf_b,
                        tf_f,
                        tf_d,
                        tf_e,
                    ]
                    extent = _affine_corners_extent(affine, arr.shape[1], arr.shape[0])
                else:
                    if tf_a < 0.0:
                        arr = arr[:, ::-1, ...] if arr.ndim == 3 else arr[:, ::-1]
                    if tf_e > 0.0:
                        arr = arr[::-1, :, ...] if arr.ndim == 3 else arr[::-1, :]
                    extent = (
                        min(float(bounds.left), float(bounds.right)),
                        max(float(bounds.left), float(bounds.right)),
                        min(float(bounds.bottom), float(bounds.top)),
                        max(float(bounds.bottom), float(bounds.top)),
                    )
                    affine = [
                        extent[0],
                        abs(tf_a),
                        0.0,
                        extent[3],
                        0.0,
                        -abs(tf_e),
                    ]
                return (
                    np.ascontiguousarray(arr),
                    extent,
                    {
                        "crs": crs,
                        "source_crs": builtin_crs,
                        "affine": affine,
                        "is_rotated": is_rotated,
                        "needs_pyproj": needs_pyproj,
                        "nodata": nodata,
                        "reader": "rasterio",
                        "is_geographic": is_geo,
                    },
                )
        except ImportError as _exc:
            _LOGGER.debug(
                "_geo_io_geotiff.load_geotiff: suppressed %s: %s",
                type(_exc).__name__,
                _exc,
            )

    return _load_geotiff_pure_python(p, band=band, allow_projected=allow_projected)


read_geotiff = load_geotiff
