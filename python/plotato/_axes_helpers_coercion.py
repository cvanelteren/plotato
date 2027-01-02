"""Unit, color, hatch, spine, and WCS grid coercion helpers for Plotato Axes."""

from __future__ import annotations

import math
import numbers
from collections.abc import Sequence
from typing import Any, TYPE_CHECKING, cast

if TYPE_CHECKING:
    from ._typing_protocols import _AxesMixinHost
    from .axes import Axes
from ._typing import ColorLike, ColorSequence, TransformLike
import numpy as np
from .colors import rgba_to_hex
from .rc import rc
from .units import units as _units
from .wcs import WcsTransform

if TYPE_CHECKING:
    pass


_INSET_COLORBAR_LOCS = frozenset(
    {"ul", "ur", "ll", "lr", "upper left", "upper right", "lower left", "lower right"}
)


_DIVERGING_CMAP_NAMES = frozenset(
    {
        "rdbu",
        "burd",
        "balance",
        "coolwarm",
        "bwr",
        "seismic",
        "piyg",
        "prgn",
        "brbg",
        "puor",
        "rdgy",
        "rdylbu",
        "rdylgn",
        "spectral",
        "vlag",
        "icefire",
        "div",
        "coldhot",
        "drywet",
        "negpos",
        "broc",
        "cork",
        "vik",
        "lisbon",
        "tofino",
        "berlin",
        "managua",
        "vanimo",
    }
)


def _is_diverging_cmap(raw_cmap: object, resolved_cmap: str) -> bool:
    candidates: list[str] = []
    if isinstance(resolved_cmap, str) and resolved_cmap:
        candidates.append(resolved_cmap)
    if isinstance(raw_cmap, str) and raw_cmap:
        candidates.append(raw_cmap)
    elif raw_cmap is not None:
        for attr in ("base_name", "name"):
            val = getattr(raw_cmap, attr, None)
            if isinstance(val, str) and val:
                candidates.append(val)
    for cand in candidates:
        key = cand.strip().lower()
        if key.endswith("_r"):
            key = key[:-2]
        if key in _DIVERGING_CMAP_NAMES:
            return True
    return False


def _coerce_zorder(zorder: object) -> int | None:
    """Normalize a Matplotlib-style numeric ``zorder`` to an ``int`` (or ``None``)."""
    if zorder is None:
        return None
    if isinstance(zorder, bool):
        raise TypeError("zorder must be a finite real number, not bool")
    if isinstance(zorder, numbers.Integral):
        return int(zorder)
    if isinstance(zorder, numbers.Real):
        zf = float(zorder)
        if not math.isfinite(zf):
            raise ValueError(f"zorder must be finite, got {zorder!r}")
        return round(zf)
    raise TypeError(f"zorder must be a finite real number, got {type(zorder).__name__}")


def _coerce_unit_pt(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, str):
        return float(
            _units(value, numeric="pt", dest="pt", fontsize=float(rc["font.size"]))
        )
    return float(value)


def _coerce_unit_in(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, str):
        return float(
            _units(value, numeric="in", dest="in", fontsize=float(rc["font.size"]))
        )
    return float(value)


def _coerce_colorbar_width_pt(value: Any) -> float | None:
    """Convert UltraPlot-style colorbar width (numeric defaults to inches) to points."""
    if value is None:
        return None
    return float(
        _units(value, numeric="in", dest="pt", fontsize=float(rc["font.size"]))
    )


def _coerce_colorbar_length(value: Any, *, is_inset: bool = False) -> float | None:
    if value is None:
        return None
    if isinstance(value, str):
        s = value.strip()
        if s.endswith("%"):
            return max(0.05, min(1.0, float(s[:-1]) / 100.0))
        pt = float(_units(s, numeric="pt", dest="pt", fontsize=float(rc["font.size"])))
        ref_w_pt = max(1.0, float(rc["refwidth"]) * 72.0)
        frac = pt / ref_w_pt
        return max(0.05, min(1.0, frac)) if is_inset else max(0.05, frac)
    return float(value)


def _normalize_hatch(
    hatch: str | Sequence[str] | None, *, strict: bool = False
) -> str | None:
    """Normalize Matplotlib hatch specs (preserving repeated/combined density tokens)."""
    if hatch is None:
        return None
    s = str(hatch).strip()
    if not s or s.lower() == "none":
        return None
    low = s.lower()
    if low in ("slash", "backslash", "cross", "plus", "horizontal", "vertical", "dots"):
        return low
    valid_chars = ("/", "\\", "x", "+", "-", "|", ".", "o", "*")
    if strict:
        bad = [ch for ch in low if ch not in valid_chars]
        if bad:
            raise ValueError(
                f"Invalid hatch pattern {hatch!r}: unsupported character(s) {''.join(bad)!r}; "
                "allowed characters are / \\ | - + x X o O . *"
            )
    kept = "".join("+" if ch == "*" else ch for ch in low if ch in valid_chars)
    return kept or "/"


def _coerce_fontsize_pt(value: object) -> float | None:
    if value is None:
        return None
    if isinstance(value, str):
        tok = value.strip().lower()
        named = {
            "xx-small": 6.0,
            "x-small": 7.5,
            "small": 9.0,
            "med-small": 9.5,
            "medium": 10.5,
            "med": 10.5,
            "med-large": 12.0,
            "large": 13.0,
            "x-large": 15.0,
            "xx-large": 18.0,
            "smaller": 9.0,
            "larger": 13.0,
        }
        if tok in named:
            return named[tok]
    return _coerce_unit_pt(value)


def _unwrap_plotato_spec(obj: Any) -> Any:
    if obj is not None and hasattr(obj, "to_plotato_spec"):
        return obj.to_plotato_spec()
    return obj


def _color_obj_to_hex(obj: object) -> str | None:
    if obj is None:
        return None
    if isinstance(obj, str):
        return obj
    if isinstance(obj, dict) and {"r", "g", "b"}.issubset(obj):
        return rgba_to_hex(
            (
                float(obj["r"]),
                float(obj["g"]),
                float(obj["b"]),
                float(obj.get("a", 1.0)),
            ),
            include_alpha=True,
        )
    return None


def _resolve_geo_color_arg(
    flag_or_color: object,
    explicit_color: str | None,
    default_hex: str,
) -> str | None:
    if explicit_color is not None:
        return str(explicit_color)
    if flag_or_color is None:
        return None
    if isinstance(flag_or_color, (bool, int, np.integer)):
        return default_hex if bool(flag_or_color) else "none"
    return str(flag_or_color)


def _coerce_single_color(c: ColorLike | ColorSequence | None) -> Any:
    """Convert an RGB/RGBA numeric tuple/list/array or custom registered color name to a hex string."""
    if c is None:
        return None
    if isinstance(c, str):
        from . import colors as _colors_mod

        low = c.strip().lower()
        custom = _colors_mod._CUSTOM_COLORS.get(low)
        if custom is not None:
            if isinstance(custom, str):
                return custom
            return rgba_to_hex(
                custom, include_alpha=(len(custom) == 4 and custom[3] < 1.0)
            )
        return c
    if isinstance(c, np.ndarray):
        is_text_arr = c.dtype.kind in ("U", "S", "T") or (
            c.dtype.kind == "O"
            and c.size > 0
            and all(isinstance(v, str) for v in c.ravel().tolist())
        )
        if not is_text_arr:
            if c.ndim == 2 and c.shape[0] > 0 and c.shape[1] in (3, 4):
                return rgba_to_hex(
                    tuple(float(v) for v in c[0]), include_alpha=(c.shape[1] == 4)
                )
            if c.ndim == 1 and c.size in (3, 4):
                return rgba_to_hex(
                    tuple(float(v) for v in c), include_alpha=(c.size == 4)
                )
        return c
    if (
        isinstance(c, (tuple, list))
        and len(c) in (3, 4)
        and all(isinstance(v, (int, float, np.number)) for v in c)
    ):
        nums = tuple(float(np.asarray(v, dtype=np.float64)) for v in c)
        return rgba_to_hex(nums, include_alpha=(len(nums) == 4))
    if isinstance(c, (tuple, list)) and len(c) > 0:
        first = _coerce_single_color(cast("ColorLike | ColorSequence | None", c[0]))
        if isinstance(first, str):
            return first
    return c


def _normalize_spine_loc_for_rust(loc: object) -> str | None:
    """Normalize UltraPlot spine/axis location (string or tuple) to a Rust-compatible string."""
    if loc is None:
        return None
    if isinstance(loc, tuple) and len(loc) == 2:
        kind = str(loc[0]).strip().lower()
        val = loc[1]
        if kind == "data" and float(val) == 0.0:
            return "zero"
        if kind == "axes" and abs(float(val) - 0.5) < 1e-6:
            return "center"
        return None
    s = str(loc).strip().lower()
    aliases = {
        "b": "bottom",
        "t": "top",
        "l": "left",
        "r": "right",
        "none": "neither",
        "off": "neither",
        "false": "neither",
    }
    return aliases.get(s, s)


def _normalize_tick_side_for_rust(loc: object, axis: str) -> str | None:
    """Return a valid Rust `Side` string for `x_tick_loc` / `y_tick_loc`, or None if unsupported by Rust Side."""
    if loc is None or isinstance(loc, (bool, tuple)):
        return None
    s = str(loc).strip().lower()
    if axis == "x":
        if s in ("t", "top"):
            return "top"
        if s in ("b", "bottom"):
            return "bottom"
        return None
    else:
        if s in ("l", "left"):
            return "left"
        if s in ("r", "right"):
            return "right"
        return None


def _normalize_tick_loc_for_rust(loc: object, axis: str) -> str | None:
    """Return a valid Rust `TickLoc` string (`bottom`/`top`/`left`/`right`/`both`/`neither`)."""
    if loc is None or isinstance(loc, tuple):
        return None
    if isinstance(loc, bool):
        if not loc:
            return "neither"
        return "bottom" if axis == "x" else "left"
    s = str(loc).strip().lower()
    if s in ("neither", "none", "off", "false", ""):
        return "neither"
    if s in ("both", "all"):
        return "both"
    if axis == "x":
        if s in ("t", "top"):
            return "top"
        if s in ("b", "bottom"):
            return "bottom"
        return None
    if s in ("l", "left"):
        return "left"
    if s in ("r", "right"):
        return "right"
    return None


def _slice_nd_plane(arr: np.ndarray, slices: Sequence[str | int] | None) -> np.ndarray:
    """Slice an ND FITS/NumPy cube to a 2D `(ny, nx)` plane using Astropy-style `slices=`."""
    if slices is None:
        return arr
    sl = tuple(slices)
    if len(sl) != arr.ndim:
        raise ValueError(
            f"slices length ({len(sl)}) must match array ndim ({arr.ndim})"
        )
    # Astropy FITS convention: slices is in FITS axis order (axis0=x, axis1=y, ...),
    # which is reversed relative to NumPy C-order (..., ny, nx).
    np_slices = tuple(reversed(sl))
    indexer: list[int | slice] = []
    remaining: list[str] = []
    for tok in np_slices:
        if isinstance(tok, str):
            low = tok.strip().lower()
            if low not in ("x", "y"):
                raise ValueError(
                    f"slices entries must be 'x', 'y', or int index, got {tok!r}"
                )
            indexer.append(slice(None))
            remaining.append(low)
        elif isinstance(tok, (int, np.integer)) and not isinstance(tok, bool):
            indexer.append(int(tok))
        else:
            raise ValueError(
                f"slices entries must be 'x', 'y', or int index, got {tok!r}"
            )
    if sorted(remaining) != ["x", "y"]:
        raise ValueError(f"slices must contain exactly one 'x' and one 'y', got {sl!r}")
    plane = np.asarray(arr[tuple(indexer)], dtype=np.float64)
    if remaining == ["x", "y"]:
        plane = plane.T
    return np.ascontiguousarray(plane, dtype=np.float64)


def _bilinear_sample_lonlat_grid(
    x_1d: np.ndarray,
    y_1d: np.ndarray,
    z: np.ndarray,
    lon_q: np.ndarray,
    lat_q: np.ndarray,
) -> np.ndarray:
    """Bilinearly sample 2D `z(y_1d, x_1d)` at `(lon_q, lat_q)` with 360-deg longitude wrap."""
    xs = np.asarray(x_1d, dtype=np.float64).ravel()
    ys = np.asarray(y_1d, dtype=np.float64).ravel()
    grid = np.asarray(z, dtype=np.float64)
    if xs.size < 2 or ys.size < 2:
        return np.full(lon_q.shape, np.nan, dtype=np.float64)
    if xs[0] > xs[-1]:
        xs = xs[::-1]
        grid = grid[:, ::-1]
    if ys[0] > ys[-1]:
        ys = ys[::-1]
        grid = grid[::-1, :]
    nx = xs.size
    ny = ys.size
    lon_mid = 0.5 * (xs[0] + xs[-1])
    lon_adj = ((lon_q - lon_mid + 180.0) % 360.0) - 180.0 + lon_mid
    fx = np.interp(
        lon_adj, xs, np.arange(nx, dtype=np.float64), left=np.nan, right=np.nan
    )
    fy = np.interp(
        lat_q, ys, np.arange(ny, dtype=np.float64), left=np.nan, right=np.nan
    )
    valid = np.isfinite(fx) & np.isfinite(fy)
    out = np.full(lon_q.shape, np.nan, dtype=np.float64)
    if not np.any(valid):
        return out
    fxs = fx[valid]
    fys = fy[valid]
    ix0 = np.floor(fxs).astype(np.intp)
    iy0 = np.floor(fys).astype(np.intp)
    ix1 = np.minimum(ix0 + 1, nx - 1)
    iy1 = np.minimum(iy0 + 1, ny - 1)
    wx = fxs - ix0
    wy = fys - iy0
    v00 = grid[iy0, ix0]
    v01 = grid[iy0, ix1]
    v10 = grid[iy1, ix0]
    v11 = grid[iy1, ix1]
    out[valid] = (
        (1.0 - wx) * (1.0 - wy) * v00
        + wx * (1.0 - wy) * v01
        + (1.0 - wx) * wy * v10
        + wx * wy * v11
    )
    return out


def _reproject_wcs_2d_grid(
    axes: Axes | _AxesMixinHost,
    x_1d: np.ndarray | None,
    y_1d: np.ndarray | None,
    z: Any,
    transform: TransformLike | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reproject a 2D gridded field from a WCS world frame onto this WCS axes' pixel grid."""
    tok = (
        transform
        if isinstance(transform, WcsTransform)
        else WcsTransform(axes, str(transform))
    )
    nrows, ncols = z.shape
    if x_1d is not None and y_1d is not None:
        xs = np.asarray(x_1d, dtype=np.float64).ravel()
        ys = np.asarray(y_1d, dtype=np.float64).ravel()
        if xs.size == ncols + 1:
            xs = 0.5 * (xs[:-1] + xs[1:])
        if ys.size == nrows + 1:
            ys = 0.5 * (ys[:-1] + ys[1:])
        # Sample input world grid to determine pixel bounding box
        sx = np.linspace(xs[0], xs[-1], min(max(xs.size, 8), 24))
        sy = np.linspace(ys[0], ys[-1], min(max(ys.size, 8), 24))
        gx, gy = np.meshgrid(sx, sy)
        px_fwd, py_fwd = tok.world_to_pixel(gx.ravel(), gy.ravel())
        fin = np.isfinite(px_fwd) & np.isfinite(py_fwd)
        if not np.any(fin):
            return (
                np.arange(ncols, dtype=np.float64),
                np.arange(nrows, dtype=np.float64),
                np.full_like(z, np.nan, dtype=np.float64),
            )
        px_min, px_max = float(np.min(px_fwd[fin])), float(np.max(px_fwd[fin]))
        py_min, py_max = float(np.min(py_fwd[fin])), float(np.max(py_fwd[fin]))
    else:
        px_min, px_max = 0.0, float(max(ncols - 1, 1))
        py_min, py_max = 0.0, float(max(nrows - 1, 1))
        sx = np.linspace(px_min, px_max, 16)
        sy = np.linspace(py_min, py_max, 16)
        gx, gy = np.meshgrid(sx, sy)
        lon_w, lat_w = tok.pixel_to_world(gx.ravel(), gy.ravel())
        fin = np.isfinite(lon_w) & np.isfinite(lat_w)
        if not np.any(fin):
            return (
                np.linspace(px_min, px_max, ncols),
                np.linspace(py_min, py_max, nrows),
                np.full_like(z, np.nan, dtype=np.float64),
            )
        lons = lon_w[fin]
        lats = lat_w[fin]
        # Handle 0/360 longitude wrap cleanly
        raw_span = float(np.max(lons) - np.min(lons))
        shifted = (lons + 180.0) % 360.0
        if float(np.max(shifted) - np.min(shifted)) < raw_span:
            lon_min = float(np.min(shifted)) - 180.0
            lon_max = float(np.max(shifted)) - 180.0
        else:
            lon_min, lon_max = float(np.min(lons)), float(np.max(lons))
        lat_min, lat_max = float(np.min(lats)), float(np.max(lats))
        xs = np.linspace(lon_min, lon_max, ncols)
        ys = np.linspace(lat_min, lat_max, nrows)

    px_1d = np.linspace(px_min, px_max, ncols)
    py_1d = np.linspace(py_min, py_max, nrows)
    px_out, py_out = np.meshgrid(px_1d, py_1d)
    lon_q, lat_q = tok.pixel_to_world(px_out.ravel(), py_out.ravel())
    reproj = _bilinear_sample_lonlat_grid(xs, ys, z, lon_q, lat_q).reshape(nrows, ncols)
    return px_1d, py_1d, np.ascontiguousarray(reproj, dtype=np.float64)
