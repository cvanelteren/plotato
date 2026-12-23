"""Axes and Mappable classes for Plotato."""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np

from . import data as _mp_data
from . import plot_types as _plot_types
from ._typing import (
    AxesExtraFormatKwargs,
    BasemapName,
    LegendLoc,
    PanelSide,
    ScalebarUnits,
    StabilityKind,
    StepWhere,
    Unpack,
    ViolinPlotExtraKwargs,
    ViolinSide,
)
from .colors import (
    Colormap,
    Cycle,
    _lookup_custom_cmap,
    parse_color_rgba,
    resolve_cmap_name,
    resolve_cycle_spec,
    rgba_to_hex,
    set_alpha,
)
from .data import (
    compute_dodged_offsets,
    encode_categories_with_order,
    extract_1d_values,
    extract_grouped_hue,
    extract_xy,
    finite_runs,
    is_categorical_array,
    is_sequence_of_sequences,
    split_negpos_runs,
    to_numeric_or_categorical,
)
from .rc import rc
from .scales import (
    DiscreteNorm,
    DivergingNorm,
    Norm as _resolve_norm,
)
from .tickers import Formatter as _resolve_formatter, Locator as _resolve_locator
from .units import edges as _compute_edges, units as _units
from .wcs import (
    WcsCoordsProxy,
    WcsOverlayProxy,
    WcsTransform,
    _is_skycoord,
    _is_wcs_transform,
    _to_deg,
    transform_xy_for_wcs,
)

_VALID_EXTEND = frozenset({"neither", "min", "max", "both"})


class _Bbox:
    """Lightweight pure-Python Matplotlib-compatible 2D bounding box shim."""

    __slots__ = ("_points",)

    def __init__(self, points: Any) -> None:
        arr = np.asarray(points, dtype=np.float64)
        if arr.shape != (2, 2):
            raise ValueError(f"_Bbox expects shape (2, 2), got {arr.shape}")
        self._points = arr.copy()

    @classmethod
    def from_bounds(cls, x0: float, y0: float, width: float, height: float) -> _Bbox:
        x0_f, y0_f = float(x0), float(y0)
        return cls([[x0_f, y0_f], [x0_f + float(width), y0_f + float(height)]])

    @classmethod
    def from_extents(cls, x0: float, y0: float, x1: float, y1: float) -> _Bbox:
        return cls([[float(x0), float(y0)], [float(x1), float(y1)]])

    @classmethod
    def null(cls) -> _Bbox:
        return cls([[math.inf, math.inf], [-math.inf, -math.inf]])

    @property
    def x0(self) -> float:
        return float(self._points[0, 0])

    @property
    def y0(self) -> float:
        return float(self._points[0, 1])

    @property
    def x1(self) -> float:
        return float(self._points[1, 0])

    @property
    def y1(self) -> float:
        return float(self._points[1, 1])

    @property
    def xmin(self) -> float:
        return min(self.x0, self.x1)

    @property
    def ymin(self) -> float:
        return min(self.y0, self.y1)

    @property
    def xmax(self) -> float:
        return max(self.x0, self.x1)

    @property
    def ymax(self) -> float:
        return max(self.y0, self.y1)

    @property
    def width(self) -> float:
        return self.x1 - self.x0

    @property
    def height(self) -> float:
        return self.y1 - self.y0

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        return (self.x0, self.y0, self.width, self.height)

    @property
    def extents(self) -> tuple[float, float, float, float]:
        return (self.x0, self.y0, self.x1, self.y1)

    @property
    def size(self) -> tuple[float, float]:
        return (self.width, self.height)

    @property
    def p0(self) -> np.ndarray:
        return self._points[0].copy()

    @property
    def p1(self) -> np.ndarray:
        return self._points[1].copy()

    @property
    def min(self) -> np.ndarray:
        return np.array([self.xmin, self.ymin], dtype=np.float64)

    @property
    def max(self) -> np.ndarray:
        return np.array([self.xmax, self.ymax], dtype=np.float64)

    @property
    def intervalx(self) -> np.ndarray:
        return self._points[:, 0].copy()

    @property
    def intervaly(self) -> np.ndarray:
        return self._points[:, 1].copy()

    def get_points(self) -> np.ndarray:
        return self._points.copy()

    def translated(self, tx: float, ty: float) -> _Bbox:
        return _Bbox.from_extents(
            self.x0 + float(tx),
            self.y0 + float(ty),
            self.x1 + float(tx),
            self.y1 + float(ty),
        )

    def transformed(self, transform: Any) -> _Bbox:
        corners = np.array(
            [
                [self.x0, self.y0],
                [self.x1, self.y0],
                [self.x1, self.y1],
                [self.x0, self.y1],
            ],
            dtype=np.float64,
        )
        t_pts = np.asarray(transform.transform(corners), dtype=np.float64)
        return _Bbox.from_extents(
            float(np.min(t_pts[:, 0])),
            float(np.min(t_pts[:, 1])),
            float(np.max(t_pts[:, 0])),
            float(np.max(t_pts[:, 1])),
        )

    def __eq__(self, other: Any) -> bool:
        if isinstance(other, _Bbox):
            return bool(np.array_equal(self._points, other._points))
        return NotImplemented

    def __repr__(self) -> str:
        return f"_Bbox([[{self.x0!r}, {self.y0!r}], [{self.x1!r}, {self.y1!r}]])"


class _CompositeTransform:
    """Lightweight composition of two 2D transforms (`first` then `second`)."""

    __slots__ = ("_first", "_second")

    def __init__(self, first: Any, second: Any) -> None:
        self._first = first
        self._second = second

    def transform(self, values: Any) -> np.ndarray:
        return np.asarray(
            self._second.transform(self._first.transform(values)), dtype=np.float64
        )

    def transform_point(self, point: Sequence[float]) -> np.ndarray:
        pt = np.asarray(point, dtype=np.float64)
        out = self.transform(pt.reshape(1, 2))
        return out[0]

    def inverted(self) -> _CompositeTransform:
        return _CompositeTransform(self._second.inverted(), self._first.inverted())

    def __add__(self, other: Any) -> _CompositeTransform:
        if hasattr(other, "transform"):
            return _CompositeTransform(self, other)
        return NotImplemented


class _Affine2D:
    """Lightweight pure-Python Matplotlib-compatible 2D affine transform shim."""

    __slots__ = ("_mtx",)

    def __init__(self, matrix: Any = None) -> None:
        if matrix is None:
            self._mtx = np.eye(3, dtype=np.float64)
        else:
            arr = np.asarray(matrix, dtype=np.float64)
            if arr.shape != (3, 3):
                raise ValueError(f"_Affine2D expects shape (3, 3), got {arr.shape}")
            self._mtx = arr.copy()

    def get_matrix(self) -> np.ndarray:
        return self._mtx.copy()

    def clear(self) -> _Affine2D:
        self._mtx = np.eye(3, dtype=np.float64)
        return self

    def translate(self, tx: float, ty: float) -> _Affine2D:
        m = np.array(
            [[1.0, 0.0, float(tx)], [0.0, 1.0, float(ty)], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        self._mtx = m @ self._mtx
        return self

    def scale(self, sx: float, sy: float | None = None) -> _Affine2D:
        sx_f = float(sx)
        sy_f = sx_f if sy is None else float(sy)
        m = np.array(
            [[sx_f, 0.0, 0.0], [0.0, sy_f, 0.0], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        self._mtx = m @ self._mtx
        return self

    def rotate(self, theta: float) -> _Affine2D:
        c = math.cos(float(theta))
        s = math.sin(float(theta))
        m = np.array(
            [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        self._mtx = m @ self._mtx
        return self

    def rotate_deg(self, degrees: float) -> _Affine2D:
        return self.rotate(math.radians(float(degrees)))

    def rotate_around(self, x: float, y: float, theta: float) -> _Affine2D:
        return self.translate(-float(x), -float(y)).rotate(theta).translate(x, y)

    def rotate_deg_around(self, x: float, y: float, degrees: float) -> _Affine2D:
        return self.rotate_around(x, y, math.radians(float(degrees)))

    def inverted(self) -> _Affine2D:
        return _Affine2D(np.linalg.inv(self._mtx))

    def transform(self, values: Any) -> np.ndarray:
        pts = np.asarray(values, dtype=np.float64)
        is_1d = pts.ndim == 1
        pts2 = pts.reshape(1, 2) if is_1d else pts
        lin = self._mtx[:2, :2]
        trans = self._mtx[:2, 2]
        out = pts2 @ lin.T + trans
        return out[0] if is_1d else out

    def transform_point(self, point: Sequence[float]) -> np.ndarray:
        pt = np.asarray(point, dtype=np.float64).ravel()
        return self.transform(pt[:2])

    def transform_bbox(self, bbox: _Bbox) -> _Bbox:
        return bbox.transformed(self)

    def __add__(self, other: Any) -> Any:
        if isinstance(other, _Affine2D):
            return _Affine2D(other._mtx @ self._mtx)
        get_mtx = getattr(other, "get_matrix", None)
        if callable(get_mtx):
            other_mtx = np.asarray(get_mtx(), dtype=np.float64)
            if other_mtx.shape == (3, 3):
                return _Affine2D(other_mtx @ self._mtx)
        if hasattr(other, "transform"):
            return _CompositeTransform(self, other)
        return NotImplemented

    def __radd__(self, other: Any) -> Any:
        get_mtx = getattr(other, "get_matrix", None)
        if callable(get_mtx):
            other_mtx = np.asarray(get_mtx(), dtype=np.float64)
            if other_mtx.shape == (3, 3):
                return _Affine2D(self._mtx @ other_mtx)
        if hasattr(other, "transform"):
            return _CompositeTransform(other, self)
        return NotImplemented

    def __repr__(self) -> str:
        return f"_Affine2D({self._mtx.tolist()!r})"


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


def _is_diverging_cmap(raw_cmap: Any, resolved_cmap: str) -> bool:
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


def _normalize_hatch(hatch: Any) -> str | None:
    """Normalize Matplotlib hatch specs (e.g. `'xxx'`, `'**'`, `'...'`) to Rust-supported hatch tokens."""
    if hatch is None:
        return None
    s = str(hatch).strip()
    if not s or s.lower() == "none":
        return None
    low = s.lower()
    if low in (
        "/",
        "//",
        "\\",
        "\\\\",
        "x",
        "xx",
        "+",
        "++",
        "-",
        "--",
        "|",
        "||",
        ".",
        "o",
    ):
        return low
    for ch in low:
        if ch in ("/", "\\", "x", "+", "-", "|", ".", "o"):
            return ch
        if ch == "*":
            return "+"
    return "/"


def _coerce_fontsize_pt(value: Any) -> float | None:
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


def _color_obj_to_hex(obj: Any) -> str | None:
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
    flag_or_color: Any,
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
    axes: Any,
    x_1d: np.ndarray | None,
    y_1d: np.ndarray | None,
    z: np.ndarray,
    transform: Any,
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


def _coerce_step_deg(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, float, np.number)):
        return float(val)
    if isinstance(val, (Sequence, np.ndarray)) and not isinstance(val, (str, bytes)):
        arr = np.asarray(val, dtype=np.float64).ravel()
        if arr.size >= 2:
            return float(abs(arr[1] - arr[0]))
        if arr.size == 1:
            return float(abs(arr[0]))
        return None
    return float(val)


def _parse_geo_labels(
    labels: Any,
    lonlabels: Any,
    latlabels: Any,
) -> tuple[bool | None, bool | None, bool | None]:
    show_labels: bool | None = None
    show_lon_labels: bool | None = None
    show_lat_labels: bool | None = None

    if labels is not None:
        if isinstance(labels, bool):
            show_labels = labels
        elif isinstance(labels, str):
            tok = labels.strip().lower()
            if tok in ("", "none", "false", "off"):
                show_labels = False
            elif tok in ("all", "both", "true", "on"):
                show_labels = True
            else:
                show_labels = True
                show_lon_labels = any(ch in tok for ch in ("b", "t"))
                show_lat_labels = any(ch in tok for ch in ("l", "r"))
        elif isinstance(labels, (tuple, list)):
            if len(labels) == 4:
                l_on, r_on, b_on, t_on = (bool(v) for v in labels)
                show_labels = l_on or r_on or b_on or t_on
                show_lon_labels = b_on or t_on
                show_lat_labels = l_on or r_on
            else:
                show_labels = any(bool(v) for v in labels)
        else:
            show_labels = bool(labels)

    if lonlabels is not None:
        if isinstance(lonlabels, bool):
            show_lon_labels = lonlabels
        elif isinstance(lonlabels, str):
            show_lon_labels = lonlabels.strip().lower() not in (
                "",
                "none",
                "false",
                "off",
            )
        else:
            show_lon_labels = bool(lonlabels)
        if show_lon_labels and show_labels is None:
            show_labels = True

    if latlabels is not None:
        if isinstance(latlabels, bool):
            show_lat_labels = latlabels
        elif isinstance(latlabels, str):
            show_lat_labels = latlabels.strip().lower() not in (
                "",
                "none",
                "false",
                "off",
            )
        else:
            show_lat_labels = bool(latlabels)
        if show_lat_labels and show_labels is None:
            show_labels = True

    return show_labels, show_lon_labels, show_lat_labels


_POLAR_THETA0_MAP: dict[str, float] = {
    "e": 0.0,
    "east": 0.0,
    "ne": 45.0,
    "northeast": 45.0,
    "n": 90.0,
    "north": 90.0,
    "nw": 135.0,
    "northwest": 135.0,
    "w": 180.0,
    "west": 180.0,
    "sw": 225.0,
    "southwest": 225.0,
    "s": 270.0,
    "south": 270.0,
    "se": 315.0,
    "southeast": 315.0,
}


def _parse_polar_theta0(val: Any) -> float | None:
    if val is None:
        return None
    if isinstance(val, str):
        tok = val.strip().lower()
        if tok in _POLAR_THETA0_MAP:
            return _POLAR_THETA0_MAP[tok]
        return float(tok)
    return float(val)


def _parse_polar_thetadir(val: Any) -> float | None:
    if val is None:
        return None
    if isinstance(val, str):
        tok = val.strip().lower()
        if tok in ("anticlockwise", "counterclockwise", "ccw", "1", "+1"):
            return 1.0
        if tok in ("clockwise", "cw", "-1"):
            return -1.0
        raise ValueError(
            f"thetadir must be 1, -1, 'anticlockwise'/'ccw', or 'clockwise'/'cw', got {val!r}"
        )
    return float(val)


def _parse_polar_rscale(val: Any) -> bool | None:
    if val is None:
        return None
    tok = str(val).strip().lower()
    if tok == "log":
        return True
    if tok == "linear":
        return False
    raise ValueError(f"rscale must be 'linear' or 'log', got {val!r}")


_TAYLOR_QUADRANT_MAP: dict[str, int] = {
    "ur": 1,
    "upper right": 1,
    "ul": 2,
    "upper left": 2,
    "ll": 3,
    "lower left": 3,
    "lr": 4,
    "lower right": 4,
}


def _parse_taylor_quadrant(val: Any) -> int | None:
    if val is None:
        return None
    if isinstance(val, str):
        tok = val.strip().lower()
        if tok in _TAYLOR_QUADRANT_MAP:
            return _TAYLOR_QUADRANT_MAP[tok]
        return int(tok)
    return int(val)


def _parse_taylor_corr_ticks(val: Any) -> list[float] | None:
    if val is None:
        return None
    if hasattr(val, "tick_values") and callable(val.tick_values):
        return [float(v) for v in val.tick_values(-1.0, 1.0)]
    arr = np.asarray(val, dtype=np.float64).ravel()
    return [float(v) for v in arr]


_ALT_AXIS_PREFIX_KEYS = frozenset(
    {
        "color",
        "label",
        "labelcolor",
        "labelsize",
        "lim",
        "min",
        "max",
        "bounds",
        "scale",
        "locator",
        "formatter",
        "ticks",
        "ticklabels",
        "tickloc",
        "tickdir",
        "ticklabelsize",
        "tickminor",
        "spineloc",
        "reverse",
        "grid",
        "gridminor",
        "minor",
        "rotation",
        "margin",
    }
)


def _prefix_alt_kwargs(kwargs: dict[str, Any], axis: str) -> dict[str, Any]:
    """Translate UltraPlot `alty(**kw)` / `altx(**kw)` shorthand keys to `Axes.format` kwargs."""
    out: dict[str, Any] = {}
    for k, v in kwargs.items():
        if k == "loc":
            out[f"{axis}loc"] = v
            continue
        if k in ("ticklabeldir", "ticklabelcolor"):
            out[f"{axis}{k}"] = v
            continue
        if k in _ALT_AXIS_PREFIX_KEYS:
            out[f"{axis}{k}"] = v
        else:
            out[k] = v
    return out


def _wrap_globe_grid(
    lon_1d: np.ndarray,
    lat_1d: np.ndarray,
    z_2d: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Wrap longitude cyclically across [-180, 180] and extend latitudes to poles [-90, 90] (UltraPlot `globe=True`)."""
    lon = np.asarray(lon_1d, dtype=np.float64).ravel()
    lat = np.asarray(lat_1d, dtype=np.float64).ravel()
    z = np.asarray(z_2d, dtype=np.float64)
    if (
        z.ndim != 2
        or lon.size != z.shape[1]
        or lat.size != z.shape[0]
        or lon.size < 2
        or lat.size < 2
    ):
        return lon, lat, z
    # Normalize longitudes to [-180, 180) and sort ascending
    lon_norm = ((lon + 180.0) % 360.0) - 180.0
    order = np.argsort(lon_norm)
    lon_s = lon_norm[order]
    z_s = z[:, order]
    # Add cyclic wrap columns at left (lon_s[-1] - 360) and right (lon_s[0] + 360)
    lon_pad = np.concatenate(([lon_s[-1] - 360.0], lon_s, [lon_s[0] + 360.0]))
    z_pad = np.concatenate((z_s[:, -1:], z_s, z_s[:, :1]), axis=1)
    # Also clamp outer edges cleanly to [-180, 180] by interpolating boundary columns if needed
    # Add pole rows at -90 and +90 if not already reaching poles
    lat_out = lat.copy()
    z_out = z_pad
    if lat_out[0] > lat_out[-1]:
        lat_out = lat_out[::-1]
        z_out = z_out[::-1, :]
    if lat_out[0] > -89.9:
        south_mean = np.full(
            (1, z_out.shape[1]), float(np.nanmean(z_out[0, :])), dtype=np.float64
        )
        lat_out = np.concatenate(([-90.0], lat_out))
        z_out = np.concatenate((south_mean, z_out), axis=0)
    if lat_out[-1] < 89.9:
        north_mean = np.full(
            (1, z_out.shape[1]), float(np.nanmean(z_out[-1, :])), dtype=np.float64
        )
        lat_out = np.concatenate((lat_out, [90.0]))
        z_out = np.concatenate((z_out, north_mean), axis=0)
    return lon_pad, lat_out, z_out


def _extract_locator_spec(obj: Any) -> tuple[Any, Any]:
    """Return `(rust_spec_or_None, resolved_locator_or_None)`."""
    if obj is None:
        return None, None
    if isinstance(obj, dict) and "kind" in obj:
        return obj, None
    if hasattr(obj, "to_plotato_spec"):
        spec = obj.to_plotato_spec()
        if spec is not None:
            return spec, obj
    if isinstance(obj, tuple) and len(obj) >= 1 and isinstance(obj[0], str):
        try:
            loc = _resolve_locator(*obj)
        except Exception:
            try:
                loc = _resolve_locator(obj[0])
            except Exception:
                return None, None
    else:
        try:
            loc = _resolve_locator(obj)
        except Exception:
            return None, None
    if hasattr(loc, "to_plotato_spec"):
        spec = loc.to_plotato_spec()
        if spec is not None:
            return spec, loc
    return None, loc


def _extract_formatter_spec(obj: Any) -> tuple[Any, Any]:
    """Return `(rust_spec_or_None, resolved_formatter_or_None)`."""
    if obj is None:
        return None, None
    if isinstance(obj, dict) and "kind" in obj:
        return obj, None
    if hasattr(obj, "to_plotato_spec"):
        spec = obj.to_plotato_spec()
        if spec is not None:
            return spec, obj
    if isinstance(obj, tuple) and len(obj) >= 1 and isinstance(obj[0], str):
        try:
            fmt = _resolve_formatter(*obj)
        except Exception:
            try:
                fmt = _resolve_formatter(obj[0])
            except Exception:
                return None, None
    else:
        try:
            fmt = _resolve_formatter(obj)
        except Exception:
            return None, None
    if hasattr(fmt, "to_plotato_spec"):
        spec = fmt.to_plotato_spec()
        if spec is not None:
            return spec, fmt
    return None, fmt


def _contiguous_true_runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Return half-open `(start, end)` index slices for each contiguous True run in 1D boolean `mask`."""
    m = np.asarray(mask, dtype=bool).ravel()
    if m.size == 0 or not np.any(m):
        return []
    padded = np.concatenate(([False], m, [False]))
    diff = np.diff(padded.astype(np.int8))
    starts = np.flatnonzero(diff == 1)
    ends = np.flatnonzero(diff == -1)
    return [(int(s), int(e)) for s, e in zip(starts, ends)]


def _compute_nice_level_edges(lo: float, hi: float, n_lvl: int = 10) -> list[float]:
    """Compute crisp rounded level edges spanning `[lo, hi]`."""
    n = max(2, int(n_lvl))
    span = hi - lo
    if np.isfinite(span) and span > 0.0:
        raw_step = span / float(n)
        exp = 10.0 ** np.floor(np.log10(raw_step))
        norm_step = raw_step / exp
        nice_steps = (1.0, 1.2, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0)
        best_step = min(nice_steps, key=lambda s: abs(s - norm_step)) * exp
        edge_lo = np.floor(lo / best_step + 1e-9) * best_step
        edge_hi = np.ceil(hi / best_step - 1e-9) * best_step
        n_bins = max(2, int(round((edge_hi - edge_lo) / best_step)))
        edges = [round(float(edge_lo + i * best_step), 10) for i in range(n_bins + 1)]
        return [0.0 if abs(v) < 1e-12 else v for v in edges]
    return np.linspace(lo, hi, n + 1).tolist()


def _parse_std_spec(
    spec: Any, default_pair: tuple[float, float]
) -> tuple[float, float]:
    if spec is True:
        return default_pair
    if isinstance(spec, (tuple, list, np.ndarray)) and len(spec) == 2:
        return (float(spec[0]), float(spec[1]))
    s = abs(float(spec))
    return (-s, s)


def _parse_pctile_spec(
    spec: Any, default_pair: tuple[float, float]
) -> tuple[float, float]:
    if spec is True:
        return default_pair
    if isinstance(spec, (tuple, list, np.ndarray)) and len(spec) == 2:
        return (float(spec[0]), float(spec[1]))
    p = float(spec)
    tail = max(0.0, (100.0 - p) * 0.5)
    return (tail, 100.0 - tail)


def _coerce_mpl_rotation_to_svg_deg(rotation: float | str) -> float:
    """Convert Matplotlib CCW-positive ``rotation`` (or ``'vertical'``/``'horizontal'``)
    to Plotato's screen-space CW-positive ``rotation_deg`` (matching SVG ``rotate()``)."""
    if isinstance(rotation, str):
        s = rotation.strip().lower()
        if s == "vertical":
            val = 90.0
        elif s == "horizontal":
            val = 0.0
        else:
            val = float(s)
    else:
        val = float(rotation)
    return 0.0 if val == 0.0 else -val


def _coerce_fontstyle_italic(
    fontstyle: str | None = None,
    style: str | None = None,
) -> bool:
    raw = fontstyle if fontstyle is not None else style
    if raw is None:
        return False
    s = str(raw).strip().lower()
    if s in ("italic", "oblique", "slanted"):
        return True
    if s in ("normal", "roman", "regular", "upright", ""):
        return False
    raise ValueError(
        f"Unsupported fontstyle {raw!r}; expected 'normal', 'italic', or 'oblique'"
    )


def _resolve_text_style(
    *,
    rotation: float | str | None = None,
    rotation_deg: float | None = None,
    fontstyle: str | None = None,
    style: str | None = None,
    border: bool | None = None,
    bordercolor: str | None = None,
    borderwidth: float | None = None,
    bbox: bool | dict[str, Any] | None = None,
    bboxcolor: str | None = None,
    bboxalpha: float | None = None,
    bboxpad: float | None = None,
    fontsize: float | None = None,
) -> dict[str, Any]:
    eff_rot = (
        float(rotation_deg)
        if rotation_deg is not None
        else (
            _coerce_mpl_rotation_to_svg_deg(rotation) if rotation is not None else None
        )
    )
    eff_italic = _coerce_fontstyle_italic(fontstyle=fontstyle, style=style)
    if border is False:
        b_col: str | None = None
        b_w: float | None = 0.0
    elif border is True or bordercolor is not None or borderwidth is not None:
        b_col = str(bordercolor) if bordercolor is not None else "white"
        b_w = float(borderwidth) if borderwidth is not None else 2.0
    else:
        b_col = None
        b_w = None

    fc: str | None = None
    ec: str | None = None
    pad: float | None = None
    radius_pt: float | None = None
    bbox_lw: float | None = None
    ba: float | None = bboxalpha
    eff_fs = (
        float(fontsize)
        if (fontsize is not None and float(fontsize) > 0.0)
        else float(rc.get("font.size", 9.0))
    )
    if isinstance(bbox, dict):
        raw_fc = bbox.get("facecolor", bbox.get("fc", bboxcolor))
        raw_ec = bbox.get("edgecolor", bbox.get("ec"))
        raw_pad = bbox.get("pad", bboxpad)
        ba = bbox.get("alpha", bboxalpha)
        fc_s = str(raw_fc).strip() if raw_fc is not None else None
        ec_s = str(raw_ec).strip() if raw_ec is not None else None
        fc = fc_s if (fc_s and fc_s.lower() != "none") else None
        ec = ec_s if (ec_s and ec_s.lower() != "none") else None

        bs_raw = bbox.get("boxstyle")
        bs_shape: str | None = None
        bs_params: dict[str, float] = {}
        if bs_raw is not None:
            bs_parts = [p.strip() for p in str(bs_raw).split(",") if p.strip()]
            if bs_parts:
                bs_shape = bs_parts[0].lower()
                for item in bs_parts[1:]:
                    if "=" not in item:
                        continue
                    k_s, v_s = item.split("=", 1)
                    try:
                        bs_params[k_s.strip().lower()] = float(v_s.strip())
                    except ValueError:
                        continue

        if raw_pad is not None:
            pad = float(raw_pad)
        elif "pad" in bs_params:
            pad = max(0.0, float(bs_params["pad"]) * eff_fs)
        else:
            pad = 2.0

        raw_rad = bbox.get("bbox_radius_pt", bbox.get("radius"))
        if raw_rad is not None:
            radius_pt = max(0.0, float(raw_rad))
        elif bs_shape is not None:
            if bs_shape in ("square", "sawtooth", "none", ""):
                radius_pt = 0.0
            elif bs_shape in ("round", "round4", "roundtooth", "circle"):
                if "rounding_size" in bs_params:
                    radius_pt = max(0.0, float(bs_params["rounding_size"]) * eff_fs)
                else:
                    radius_pt = 0.25 * eff_fs

        raw_blw = bbox.get("bbox_linewidth", bbox.get("linewidth", bbox.get("lw")))
        if raw_blw is not None:
            bbox_lw = float(raw_blw)
    elif bbox is True or bboxcolor is not None or bboxpad is not None:
        fc = str(bboxcolor) if bboxcolor is not None else "white"
        ec = "#333333" if bbox is True else None
        pad = float(bboxpad) if bboxpad is not None else 2.0

    if fc is not None and ba is not None:
        try:
            r, g, b, _ = parse_color_rgba(fc)
            fc = rgba_to_hex(
                (r, g, b, max(0.0, min(1.0, float(ba)))), include_alpha=True
            )
        except Exception:
            pass

    return {
        "rotation_deg": eff_rot,
        "italic": eff_italic,
        "border_color": b_col,
        "border_width": b_w,
        "bbox_facecolor": fc,
        "bbox_edgecolor": ec,
        "bbox_pad": pad,
        "bbox_radius_pt": radius_pt,
        "bbox_linewidth": bbox_lw,
    }


def _normalize_guide_loc(loc: str | None, default: str = "ur") -> str:
    if loc is None:
        return default
    key = str(loc).strip().lower()
    aliases = {
        "upper right": "ur",
        "upper_right": "ur",
        "upper-right": "ur",
        "best": "ur",
        "upper left": "ul",
        "upper_left": "ul",
        "upper-left": "ul",
        "lower left": "ll",
        "lower_left": "ll",
        "lower-left": "ll",
        "lower right": "lr",
        "lower_right": "lr",
        "lower-right": "lr",
        "upper center": "uc",
        "upper_center": "uc",
        "upper-center": "uc",
        "lower center": "lc",
        "lower_center": "lc",
        "lower-center": "lc",
        "center left": "cl",
        "center_left": "cl",
        "center-left": "cl",
        "center right": "cr",
        "center_right": "cr",
        "center-right": "cr",
        "center": "c",
        "top": "t",
        "outer top": "t",
        "outer_top": "t",
        "outer-top": "t",
        "bottom": "b",
        "outer bottom": "b",
        "outer_bottom": "b",
        "outer-bottom": "b",
        "left": "l",
        "outer left": "l",
        "outer_left": "l",
        "outer-left": "l",
        "right": "r",
        "outer right": "r",
        "outer_right": "r",
        "outer-right": "r",
    }
    return aliases.get(key, key)


def _coerce_handle_color(val: Any, *, allow_none: bool = False) -> str | None:
    if val is None:
        return None
    if isinstance(val, str):
        s = val.strip()
        if not s:
            return None
        if s.lower() in ("none", "transparent"):
            return "none" if allow_none else None
        try:
            g = float(s)
        except ValueError:
            g = -1.0
        if 0.0 <= g <= 1.0:
            return rgba_to_hex((g, g, g, 1.0), include_alpha=False)
        return s
    if isinstance(val, np.ndarray):
        if val.ndim == 2 and val.shape[0] > 0:
            val = val[0]
        if val.ndim == 1 and val.size in (3, 4):
            return rgba_to_hex(tuple(float(x) for x in val), include_alpha=True)
        return None
    if isinstance(val, (tuple, list)):
        if len(val) in (3, 4) and all(
            isinstance(v, (int, float, np.number)) for v in val
        ):
            return rgba_to_hex(tuple(float(x) for x in val), include_alpha=True)
        if len(val) > 0:
            return _coerce_handle_color(val[0])
    return None


def _extract_axes_last_series_entry(
    ax: Axes,
    figure_spec_cache: dict[str, Any] | None = None,
) -> dict[str, Any]:
    spec_doc: dict[str, Any] | None = None
    if figure_spec_cache is not None and "doc" in figure_spec_cache:
        spec_doc = figure_spec_cache["doc"]
    else:
        try:
            spec_doc = json.loads(ax._handle.to_json())
            if figure_spec_cache is not None:
                figure_spec_cache["doc"] = spec_doc
        except Exception:
            spec_doc = None
    if isinstance(spec_doc, dict):
        for ax_spec in spec_doc.get("axes", ()):
            if int(ax_spec.get("id", -1)) == ax._id:
                series_list = ax_spec.get("series") or []
                if series_list:
                    last = series_list[-1]
                    if isinstance(last, dict) and len(last) == 1:
                        variant, inner = next(iter(last.items()))
                        d: dict[str, Any] = {}
                        vlow = str(variant).lower()
                        if vlow in (
                            "fillbetween",
                            "bar",
                            "histogram",
                            "boxplot",
                            "violinplot",
                        ):
                            d["kind"] = "patch"
                        elif vlow == "scatter":
                            d["kind"] = "marker"
                        else:
                            d["kind"] = "line"
                        if isinstance(inner, dict):
                            col = _color_obj_to_hex(inner.get("color"))
                            if col is not None:
                                d["color"] = col
                            if inner.get("label"):
                                d["label"] = str(inner["label"])
                            if inner.get("linewidth") is not None:
                                d["linewidth"] = float(inner["linewidth"])
                            if (
                                inner.get("marker") is not None
                                and inner.get("marker") != "None"
                            ):
                                d["marker"] = str(inner["marker"])
                            if inner.get("alpha") is not None:
                                d["alpha"] = float(inner["alpha"])
                        return d
    return {"kind": "line"}


def _handle_to_entry_dict(
    h: Any,
    *,
    figure_spec_cache: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if isinstance(h, tuple):
        sub_entries = [
            _handle_to_entry_dict(sub, figure_spec_cache=figure_spec_cache)
            for sub in h
            if sub is not None
        ]
        if not sub_entries:
            return {"kind": "line"}
        primary = dict(sub_entries[0])
        if not primary.get("label"):
            for sub_d in sub_entries[1:]:
                if sub_d.get("label"):
                    primary["label"] = sub_d["label"]
                    break
        primary["kind"] = "tuple"
        primary["swatches"] = sub_entries
        primary["tuple_entries"] = sub_entries
        return primary
    if hasattr(h, "to_dict") and callable(h.to_dict):
        return dict(h.to_dict())
    if isinstance(h, dict):
        return dict(h)
    if isinstance(h, Mappable):
        try:
            col = Colormap(h.colormap).sample(0.5)
        except Exception:
            col = "#1f77b4"
        return {"color": col, "kind": "patch"}
    if isinstance(h, Axes):
        return _extract_axes_last_series_entry(h, figure_spec_cache=figure_spec_cache)

    d: dict[str, Any] = {}
    kind_val = getattr(h, "kind", None)
    if isinstance(kind_val, str):
        d["kind"] = kind_val
    col = _coerce_handle_color(getattr(h, "color", None))
    if col is None and hasattr(h, "get_color") and callable(h.get_color):
        col = _coerce_handle_color(h.get_color())
    if col is None and hasattr(h, "get_facecolor") and callable(h.get_facecolor):
        col = _coerce_handle_color(h.get_facecolor())
        d.setdefault("kind", "patch")
    if col is not None:
        d["color"] = col
    ec = _coerce_handle_color(getattr(h, "edgecolor", None), allow_none=True)
    if ec is None and hasattr(h, "get_edgecolor") and callable(h.get_edgecolor):
        ec = _coerce_handle_color(h.get_edgecolor(), allow_none=True)
    if ec is None:
        ec = _coerce_handle_color(getattr(h, "markeredgecolor", None), allow_none=True)
    if (
        ec is None
        and hasattr(h, "get_markeredgecolor")
        and callable(h.get_markeredgecolor)
    ):
        ec = _coerce_handle_color(h.get_markeredgecolor(), allow_none=True)
    if ec is not None:
        d["edgecolor"] = ec
    mfc = _coerce_handle_color(getattr(h, "markerfacecolor", None), allow_none=True)
    if (
        mfc is None
        and hasattr(h, "get_markerfacecolor")
        and callable(h.get_markerfacecolor)
    ):
        mfc = _coerce_handle_color(h.get_markerfacecolor(), allow_none=True)
    if mfc is not None:
        d["markerfacecolor"] = mfc
        if "edgecolor" not in d and "color" in d:
            d["edgecolor"] = d["color"]
    mew = getattr(h, "markeredgewidth", None)
    if (
        mew is None
        and hasattr(h, "get_markeredgewidth")
        and callable(h.get_markeredgewidth)
    ):
        mew = h.get_markeredgewidth()
    if isinstance(mew, (int, float, np.number)):
        d["markeredgewidth"] = float(mew)
    ls = getattr(h, "linestyle", None)
    if ls is None and hasattr(h, "get_linestyle") and callable(h.get_linestyle):
        ls = h.get_linestyle()
    if isinstance(ls, str) and ls.lower() != "none":
        d["linestyle"] = ls
    lw = getattr(h, "linewidth", None)
    if lw is None and hasattr(h, "get_linewidth") and callable(h.get_linewidth):
        lw = h.get_linewidth()
    if isinstance(lw, (int, float, np.number)):
        d["linewidth"] = float(lw)
    mk = getattr(h, "marker", None)
    if mk is None and hasattr(h, "get_marker") and callable(h.get_marker):
        mk = h.get_marker()
    if isinstance(mk, str) and mk.lower() != "none":
        d["marker"] = mk
    ms = getattr(h, "markersize", None)
    if ms is None and hasattr(h, "get_markersize") and callable(h.get_markersize):
        ms = h.get_markersize()
    if isinstance(ms, (int, float, np.number)):
        d["markersize"] = float(ms)
    ht = getattr(h, "hatch", None)
    if ht is None and hasattr(h, "get_hatch") and callable(h.get_hatch):
        ht = h.get_hatch()
    if isinstance(ht, str) and ht:
        d["hatch"] = ht
    al = getattr(h, "alpha", None)
    if al is None and hasattr(h, "get_alpha") and callable(h.get_alpha):
        al = h.get_alpha()
    if isinstance(al, (int, float, np.number)):
        d["alpha"] = float(al)
    lbl = getattr(h, "label", None)
    if lbl is None and hasattr(h, "get_label") and callable(h.get_label):
        lbl = h.get_label()
    if lbl is not None and not str(lbl).startswith("_"):
        d["label"] = str(lbl)
    if "kind" not in d and "marker" in d and "linestyle" not in d:
        d["kind"] = "marker"
    return d


def _build_legend_entries(
    handles: Sequence[Any] | None = None,
    labels: Sequence[Any] | None = None,
) -> list[dict[str, Any]] | None:
    if handles is None and labels is None:
        return None
    cache: dict[str, Any] = {}
    entries: list[dict[str, Any]] = []
    if handles is not None and labels is not None:
        for h, lbl in zip(handles, labels):
            d = _handle_to_entry_dict(h, figure_spec_cache=cache)
            if lbl is not None:
                d["label"] = str(lbl)
            entries.append(d)
    elif handles is not None:
        for idx, h in enumerate(handles):
            d = _handle_to_entry_dict(h, figure_spec_cache=cache)
            if "label" not in d or not d["label"]:
                d["label"] = (
                    f"Series {idx + 1}"
                    if isinstance(h, (tuple, dict, Axes, Mappable, _ArtistHandle))
                    else str(h)
                )
            entries.append(d)
    elif labels is not None:
        for lbl in labels:
            if hasattr(lbl, "to_dict") and callable(lbl.to_dict):
                entries.append(dict(lbl.to_dict()))
            elif isinstance(lbl, dict):
                entries.append(dict(lbl))
            else:
                entries.append({"label": str(lbl)})
    return entries


def _is_duck_xarray_dataarray(obj: Any) -> bool:
    return (
        not isinstance(obj, Mapping)
        and hasattr(obj, "dims")
        and hasattr(obj, "coords")
        and hasattr(obj, "values")
        and not hasattr(obj, "data_vars")
    )


def _is_duck_pint_quantity(obj: Any) -> bool:
    return (
        not isinstance(obj, Mapping)
        and hasattr(obj, "magnitude")
        and hasattr(obj, "units")
    )


def _format_xarray_label(obj: Any, fallback: str | None = None) -> str | None:
    attrs = getattr(obj, "attrs", None)
    if not isinstance(attrs, Mapping):
        attrs = {}
    name = (
        attrs.get("long_name")
        or attrs.get("standard_name")
        or getattr(obj, "name", None)
        or fallback
    )
    units_val = attrs.get("units")
    if name and units_val:
        return f"{name} [{units_val}]"
    if name:
        return str(name)
    if units_val:
        return f"[{units_val}]"
    return None


def _to_float_array(obj: Any) -> np.ndarray:
    """Convert array-like (including MaskedArray, Polars/Narwhals/PyArrow) to float64 with masked entries as NaN."""
    if _mp_data._is_narwhals_object(obj):
        native = obj.to_native()
        if native is not obj:
            return _to_float_array(native)
    if isinstance(obj, np.ma.MaskedArray):
        return np.asarray(np.ma.filled(obj, np.nan), dtype=np.float64)
    if (
        not isinstance(obj, np.ndarray)
        and hasattr(obj, "to_numpy")
        and callable(obj.to_numpy)
    ):
        try:
            arr = obj.to_numpy()
        except Exception:
            arr = obj.to_numpy(zero_copy_only=False)
        return np.asarray(arr, dtype=np.float64)
    return np.asarray(obj, dtype=np.float64)


def _format_pint_label(obj: Any) -> str | None:
    u = getattr(obj, "units", None)
    if u is None:
        return None
    if isinstance(u, str):
        u_str = u.strip()
        return f"[{u_str}]" if u_str else None
    ufmt = rc.get("unitformat", None) if rc.is_explicit("unitformat") else None
    if isinstance(ufmt, str) and ufmt.strip():
        fmt_s = ufmt.strip()
        try:
            u_str = format(u, fmt_s)
        except Exception:
            try:
                u_str = f"{u:~}"
            except Exception:
                u_str = str(u)
        u_str = u_str.strip()
        return u_str if u_str else None
    try:
        u_str = f"{u:~}"
    except Exception:
        u_str = str(u)
    u_str = u_str.strip()
    return f"[{u_str}]" if u_str else None


def _coerce_single_color(c: Any) -> Any:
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
        if c.ndim == 2 and c.shape[0] > 0 and c.shape[1] in (3, 4):
            return rgba_to_hex(
                tuple(float(v) for v in c[0]), include_alpha=(c.shape[1] == 4)
            )
        if c.ndim == 1 and c.size in (3, 4):
            return rgba_to_hex(tuple(float(v) for v in c), include_alpha=(c.size == 4))
        return c
    if (
        isinstance(c, (tuple, list))
        and len(c) in (3, 4)
        and all(isinstance(v, (int, float, np.number)) for v in c)
    ):
        return rgba_to_hex(tuple(float(v) for v in c), include_alpha=(len(c) == 4))
    if isinstance(c, (tuple, list)) and len(c) > 0:
        first = _coerce_single_color(c[0])
        if isinstance(first, str):
            return first
    return c


class _StickyEdges:
    """Matplotlib-compatible `artist.sticky_edges` container."""

    def __init__(self) -> None:
        self.x: list[float] = []
        self.y: list[float] = []


class _ArtistBase:
    """Base class providing a no-op `draw()` so Seaborn's `super(...).draw(renderer)` succeeds."""

    def draw(self, renderer: Any = None) -> None:
        return None


class _ArtistHandle(_ArtistBase):
    """Lightweight Matplotlib-compatible artist handle for lines, bars, violins, boxes, and patches."""

    def __init__(
        self,
        ax: Axes,
        *,
        kind: str = "line",
        label: str | None = None,
        color: Any = None,
        edgecolor: Any = None,
        linewidth: float | None = None,
        linestyle: str | None = None,
        marker: str | None = None,
        markersize: float | None = None,
        markerfacecolor: Any = None,
        markeredgecolor: Any = None,
        markeredgewidth: float | None = None,
        drawstyle: str | None = None,
        alpha: float | None = None,
        hatch: str | None = None,
        sizes: Any = None,
        edgecolors: Any = None,
        patches: list[Any] | None = None,
        series_idx: int | None = None,
        offsets: Any = None,
    ) -> None:
        self._ax = ax
        self.axes = ax
        self.figure = getattr(ax, "_figure", None) if ax is not None else None
        self._series_idx: int | None = series_idx
        self._in_draw_hook: bool = False
        self.kind = kind
        self.label = label
        self.color = color
        self.edgecolor = edgecolor
        self.linewidth = linewidth
        self.linestyle = linestyle
        self.marker = marker
        self.markersize = markersize
        self.markerfacecolor = markerfacecolor
        self.markeredgecolor = markeredgecolor
        self.markeredgewidth = markeredgewidth
        self.drawstyle = drawstyle
        self.alpha = alpha
        self.hatch = hatch
        self._sizes = sizes
        self._edgecolors = edgecolors
        self._offsets: np.ndarray = (
            np.asarray(offsets, dtype=np.float64).reshape(-1, 2)
            if offsets is not None
            else np.empty((0, 2), dtype=np.float64)
        )
        self._path_effects: list[Any] = []
        self._paths: list[Any] = [np.zeros((2, 2), dtype=np.float64)]
        self.patches: list[Any] = list(patches) if patches is not None else []
        self.sticky_edges = _StickyEdges()
        if (
            ax is not None
            and isinstance(label, str)
            and label
            and not label.startswith("_")
            and hasattr(ax, "_labeled_handles")
        ):
            ax._labeled_handles.append(self)

    def __setattr__(self, name: str, value: Any) -> None:
        object.__setattr__(self, name, value)
        # Seaborn's swarmplot attaches a custom `points.draw` bound method (Beeswarm)
        # expecting `fig.canvas.draw()` to run it. Invoke it immediately once attached.
        if (
            name == "draw"
            and callable(value)
            and not getattr(self, "_in_draw_hook", False)
            and getattr(self, "_ax", None) is not None
        ):
            object.__setattr__(self, "_in_draw_hook", True)
            try:
                fig = getattr(self._ax, "_figure", None)
                renderer = (
                    fig.canvas.get_renderer()
                    if (fig is not None and hasattr(fig, "canvas"))
                    else None
                )
                value(renderer)
            except Exception:
                pass
            finally:
                object.__setattr__(self, "_in_draw_hook", False)

    def get_label(self) -> str:
        return "" if self.label is None else str(self.label)

    def set_label(self, s: Any) -> None:
        self.label = None if s is None else str(s)

    def get_color(self) -> Any:
        if self.color is not None:
            return self.color
        return Cycle(rc["cycle"]).color_at(0)

    def get_facecolor(self) -> Any:
        if self.color is not None:
            return self.color
        return Cycle(rc["cycle"]).color_at(0)

    def get_facecolors(self) -> np.ndarray:
        c = self.color
        if c is None:
            return np.empty((0, 4), dtype=np.float64)
        try:
            arr = np.asarray(c, dtype=np.float64)
            if arr.ndim == 2 and arr.shape[1] in (3, 4):
                return arr
        except Exception:
            pass
        return np.empty((0, 4), dtype=np.float64)

    def get_sizes(self) -> np.ndarray:
        if self._sizes is None:
            return np.array([36.0], dtype=np.float64)
        arr = np.asarray(self._sizes, dtype=np.float64).ravel()
        return arr if arr.size > 0 else np.array([36.0], dtype=np.float64)

    def get_datalim(self, transData: Any = None) -> _Bbox:
        offs = self._offsets
        if offs.size == 0:
            return _Bbox.null()
        finite = np.isfinite(offs[:, 0]) & np.isfinite(offs[:, 1])
        if not np.any(finite):
            return _Bbox.null()
        pts = offs[finite]
        return _Bbox.from_extents(
            float(np.min(pts[:, 0])),
            float(np.min(pts[:, 1])),
            float(np.max(pts[:, 0])),
            float(np.max(pts[:, 1])),
        )

    def remove(self) -> None:
        return None

    def set_color(self, c: Any) -> None:
        self.color = c
        if self._ax is not None and self._series_idx is not None:
            self._ax._sync_artist_color(self, c)

    def set_facecolor(self, c: Any) -> None:
        self.color = c
        if self._ax is not None and self._series_idx is not None:
            self._ax._sync_artist_color(self, c)

    def set_facecolors(self, c: Any) -> None:
        self.color = c
        if self._ax is not None and self._series_idx is not None:
            self._ax._sync_artist_facecolors(self, c)

    def set_edgecolor(self, c: Any) -> None:
        self.edgecolor = c

    def set_edgecolors(self, c: Any) -> None:
        self._edgecolors = c

    def set_alpha(self, a: Any) -> None:
        self.alpha = None if a is None else float(a)

    def set_linewidth(self, lw: Any) -> None:
        self.linewidth = None if lw is None else float(lw)

    def set_linewidths(self, lw: Any) -> None:
        self.linewidth = lw

    def set_linestyle(self, ls: Any) -> None:
        self.linestyle = None if ls is None else str(ls)

    def get_markerfacecolor(self) -> Any:
        return self.markerfacecolor

    def set_markerfacecolor(self, c: Any) -> None:
        self.markerfacecolor = c

    get_mfc = get_markerfacecolor
    set_mfc = set_markerfacecolor

    def get_markeredgecolor(self) -> Any:
        return self.markeredgecolor

    def set_markeredgecolor(self, c: Any) -> None:
        self.markeredgecolor = c

    get_mec = get_markeredgecolor
    set_mec = set_markeredgecolor

    def get_markeredgewidth(self) -> float | None:
        return self.markeredgewidth

    def set_markeredgewidth(self, ew: float | None) -> None:
        self.markeredgewidth = None if ew is None else float(ew)

    get_mew = get_markeredgewidth
    set_mew = set_markeredgewidth

    def get_drawstyle(self) -> str | None:
        return self.drawstyle

    def set_drawstyle(self, drawstyle: str | None) -> None:
        self.drawstyle = drawstyle
        if self._ax is not None and self._series_idx is not None:
            self._ax._handle.set_series_step(
                self._ax._id,
                int(self._series_idx),
                None if drawstyle is None else str(drawstyle),
            )

    get_ds = get_drawstyle
    set_ds = set_drawstyle

    def set_sizes(self, s: Any) -> None:
        self._sizes = s
        if self._ax is not None and self._series_idx is not None:
            self._ax._sync_artist_sizes(self, s)

    def set_zorder(self, z: Any) -> None:
        pass

    def set_visible(self, b: bool) -> None:
        pass

    def get_visible(self) -> bool:
        return True

    def get_offsets(self) -> np.ndarray:
        return self._offsets.copy()

    def set_offsets(self, offsets: Any) -> None:
        arr = np.asarray(offsets, dtype=np.float64)
        if arr.ndim == 2 and arr.shape[1] >= 2:
            self._offsets = arr[:, :2].copy()
            if self._ax is not None and self._series_idx is not None:
                self._ax._sync_artist_offsets(self, self._offsets)

    def get_zorder(self) -> float:
        return 1.0

    def get_solid_capstyle(self) -> str:
        return "projecting"

    def get_solid_joinstyle(self) -> str:
        return "round"

    def get_dash_capstyle(self) -> str:
        return "butt"

    def get_dash_joinstyle(self) -> str:
        return "round"

    def get_markerfacecolor(self) -> Any:
        return self.get_color()

    def get_markeredgecolor(self) -> Any:
        return self.edgecolor if self.edgecolor is not None else self.get_color()

    def get_markeredgewidth(self) -> float:
        return 1.0

    def get_drawstyle(self) -> str:
        return "default"

    def get_xdata(self, orig: bool = True) -> np.ndarray:
        return np.empty(0, dtype=np.float64)

    def get_ydata(self, orig: bool = True) -> np.ndarray:
        return np.empty(0, dtype=np.float64)

    def get_data(self, orig: bool = True) -> tuple[np.ndarray, np.ndarray]:
        return (self.get_xdata(orig), self.get_ydata(orig))

    def is_dashed(self) -> bool:
        return self.linestyle in ("--", ":", "-.", "dashed", "dotted", "dashdot")

    def get_children(self) -> list[Any]:
        return list(self.patches)

    def get_edgecolor(self) -> Any:
        return self.edgecolor

    def get_edgecolors(self) -> np.ndarray:
        if self._edgecolors is not None:
            return np.asarray(self._edgecolors)
        if self.edgecolor is None or str(self.edgecolor).strip().lower() == "none":
            return np.empty((0, 4), dtype=np.float64)
        try:
            rgba = parse_color_rgba(str(self.edgecolor))
            return np.asarray([rgba], dtype=np.float64)
        except Exception:
            return np.empty((0, 4), dtype=np.float64)

    def get_sizes(self) -> np.ndarray:
        if self._sizes is None:
            return np.asarray([36.0], dtype=np.float64)
        arr = np.asarray(self._sizes, dtype=np.float64).ravel()
        return arr if arr.size > 0 else np.asarray([36.0], dtype=np.float64)

    def get_linewidth(self) -> Any:
        val = float(self.linewidth) if self.linewidth is not None else 0.8
        if self.kind == "marker":
            return np.array([val], dtype=np.float64)
        return val

    def get_linewidths(self) -> np.ndarray:
        val = float(self.linewidth) if self.linewidth is not None else 0.8
        return np.array([val], dtype=np.float64)

    def get_linestyle(self) -> str | None:
        return self.linestyle

    def get_marker(self) -> str | None:
        return self.marker

    def get_markersize(self) -> float | None:
        return self.markersize

    def get_alpha(self) -> float | None:
        return self.alpha

    def get_hatch(self) -> str | None:
        return self.hatch

    def get_paths(self) -> list[Any]:
        return list(self._paths)

    def set_path_effects(self, path_effects: Any) -> _ArtistHandle:
        self._path_effects = list(path_effects) if path_effects is not None else []
        return self

    def get_path_effects(self) -> list[Any]:
        return list(self._path_effects)

    def format(self, **kwargs: Any) -> Axes:
        return self._ax.format(**kwargs)


class _ArtistList(list):
    """List of `_ArtistHandle` objects that supports unpacking, indexing, len(), and `.format(...)` chaining."""

    def __init__(self, ax: Axes, items: Sequence[_ArtistHandle] = ()) -> None:
        super().__init__(items)
        self._ax = ax

    def format(self, **kwargs: Any) -> Axes:
        return self._ax.format(**kwargs)

    def set_path_effects(self, path_effects: Any) -> _ArtistList:
        for item in self:
            if hasattr(item, "set_path_effects"):
                item.set_path_effects(path_effects)
        return self


class _SpineProxy:
    """Matplotlib-compatible spine proxy (`ax.spines['top']`, `'bottom'`, `'left'`, `'right'`)."""

    def __init__(self, ax: Axes, side: str, *, visible: bool = True) -> None:
        self._ax = ax
        self._side = side
        self._visible = bool(visible)
        self._color: str | None = None
        self._linewidth: float | None = None
        self._position: Any = None
        self._bounds: tuple[float, float] | None = None
        self._alpha: float | None = None
        self._linestyle: str | None = None
        self._zorder: float | None = None

    def set_visible(self, b: bool) -> None:
        self._visible = bool(b)
        self._ax._sync_spines_from_proxies()

    def get_visible(self) -> bool:
        return self._visible

    def set_color(self, c: Any) -> None:
        self._color = None if c is None else (_coerce_single_color(c) or str(c))
        if self._color is not None:
            side_kw_map = {
                "bottom": "spine_color_bottom",
                "top": "spine_color_top",
                "left": "spine_color_left",
                "right": "spine_color_right",
            }
            kw_name = side_kw_map.get(self._side)
            if kw_name is not None:
                self._ax._format_meta[kw_name] = self._color
                self._ax._handle.format_axes(self._ax._id, **{kw_name: self._color})

    set_edgecolor = set_color

    def get_color(self) -> str | None:
        return self._color

    get_edgecolor = get_color

    def set_linewidth(self, w: Any) -> None:
        self._linewidth = None if w is None else float(w)
        if self._linewidth is not None:
            side_kw_map = {
                "bottom": "spine_lw_bottom",
                "top": "spine_lw_top",
                "left": "spine_lw_left",
                "right": "spine_lw_right",
            }
            kw_name = side_kw_map.get(self._side)
            if kw_name is not None:
                self._ax._format_meta[kw_name] = self._linewidth
                self._ax._handle.format_axes(self._ax._id, **{kw_name: self._linewidth})
            else:
                self._ax._format_meta["spine_linewidth"] = self._linewidth
                self._ax._handle.format_axes(
                    self._ax._id, spine_linewidth=self._linewidth
                )

    set_lw = set_linewidth

    def get_linewidth(self) -> float | None:
        return self._linewidth

    def set_position(self, position: Any) -> None:
        self._position = position
        self._ax._spine_offsets[self._side] = position
        if isinstance(position, (tuple, list)) and len(position) == 2:
            kind = str(position[0]).strip().lower()
            try:
                val = float(position[1])
            except (TypeError, ValueError):
                val = None
            if val is not None:
                if kind == "axes":
                    self._ax._handle.set_spine_offset(
                        self._ax._id,
                        self._side,
                        axes_frac=val,
                        outward_pt=None,
                    )
                    return
                if kind == "outward":
                    self._ax._handle.set_spine_offset(
                        self._ax._id,
                        self._side,
                        axes_frac=None,
                        outward_pt=val,
                    )
                    return
        if self._side in ("bottom", "top"):
            loc_str = _normalize_spine_loc_for_rust(position)
            if loc_str is not None:
                self._ax._handle.format_axes(self._ax._id, x_spine_loc=loc_str)
        else:
            loc_str = _normalize_spine_loc_for_rust(position)
            if loc_str is not None:
                self._ax._handle.format_axes(self._ax._id, y_spine_loc=loc_str)

    def set_bounds(self, low: Any = None, high: Any = None) -> None:
        if low is None:
            self._bounds = None
            return
        if (
            high is None
            and isinstance(low, (tuple, list, np.ndarray))
            and len(low) == 2
        ):
            lo, hi = float(low[0]), float(low[1])
        else:
            lo, hi = float(low), float(high)
        self._bounds = (lo, hi)
        if self._side in ("bottom", "top"):
            self._ax._handle.format_axes(self._ax._id, x_bounds=(lo, hi))
        else:
            self._ax._handle.format_axes(self._ax._id, y_bounds=(lo, hi))

    def get_bounds(self) -> tuple[float, float] | None:
        return self._bounds

    def set_alpha(self, alpha: Any) -> None:
        self._alpha = None if alpha is None else float(alpha)

    def set_linestyle(self, ls: Any) -> None:
        self._linestyle = None if ls is None else str(ls)

    def set_zorder(self, z: Any) -> None:
        self._zorder = None if z is None else float(z)


class _TickLabelProxy:
    """Lightweight tick label text proxy returned by `get_xticklabels()` / `get_yticklabels()`."""

    def __init__(
        self,
        text: str,
        visible: bool = True,
        *,
        ax: Axes | None = None,
        axis: str | None = None,
    ) -> None:
        self._text = str(text)
        self._visible = bool(visible)
        self._ax = ax
        self._axis = axis
        self._rotation: Any = 0.0
        self._ha: str = "center"
        self._va: str = "baseline"
        self._color: Any = None
        self._fontsize: Any = 8.5
        self._fontweight: Any = "normal"

    def get_text(self) -> str:
        return self._text

    def set_text(self, s: Any) -> None:
        self._text = str(s)

    def get_visible(self) -> bool:
        return self._visible

    def set_visible(self, b: bool) -> None:
        self._visible = bool(b)

    def get_children(self) -> list[Any]:
        return []

    def set_rotation(self, angle: Any) -> None:
        self._rotation = angle
        if self._ax is not None and self._axis in ("x", "y") and angle is not None:
            rot_val = (
                90.0
                if str(angle).lower() == "vertical"
                else (0.0 if str(angle).lower() == "horizontal" else float(angle))
            )
            if self._axis == "x":
                self._ax._handle.format_axes(self._ax._id, tick_rotation_x=rot_val)
            else:
                self._ax._handle.format_axes(self._ax._id, tick_rotation_y=rot_val)

    def get_rotation(self) -> Any:
        return self._rotation

    def set_horizontalalignment(self, ha: str) -> None:
        self._ha = str(ha)

    set_ha = set_horizontalalignment

    def get_horizontalalignment(self) -> str:
        return self._ha

    get_ha = get_horizontalalignment

    def set_verticalalignment(self, va: str) -> None:
        self._va = str(va)

    set_va = set_verticalalignment

    def get_verticalalignment(self) -> str:
        return self._va

    get_va = get_verticalalignment

    def set_fontweight(self, weight: Any) -> None:
        self._fontweight = weight
        if self._ax is not None and self._axis in ("x", "y") and weight is not None:
            w_str = str(weight)
            if self._axis == "x":
                self._ax._format_meta["xticklabelweight"] = w_str
                self._ax._handle.format_axes(self._ax._id, tick_label_weight_x=w_str)
            else:
                self._ax._format_meta["yticklabelweight"] = w_str
                self._ax._handle.format_axes(self._ax._id, tick_label_weight_y=w_str)

    set_weight = set_fontweight

    def get_fontweight(self) -> Any:
        return self._fontweight

    get_weight = get_fontweight

    def set_color(self, color: Any) -> None:
        self._color = color
        if self._ax is not None and self._axis in ("x", "y") and color is not None:
            col_str = _coerce_single_color(color) or str(color)
            if self._axis == "x":
                self._ax._format_meta["xticklabelcolor"] = col_str
                self._ax._handle.format_axes(self._ax._id, tick_label_color_x=col_str)
            else:
                self._ax._format_meta["yticklabelcolor"] = col_str
                self._ax._handle.format_axes(self._ax._id, tick_label_color_y=col_str)

    def get_color(self) -> Any:
        return self._color

    def set_fontsize(self, size: Any) -> None:
        self._fontsize = size
        if self._ax is not None and self._axis in ("x", "y") and size is not None:
            fs_pt = _coerce_fontsize_pt(size)
            if fs_pt is not None:
                if self._axis == "x":
                    self._ax._format_meta["xticklabelsize"] = fs_pt
                    self._ax._handle.format_axes(self._ax._id, tick_label_size_x=fs_pt)
                else:
                    self._ax._format_meta["yticklabelsize"] = fs_pt
                    self._ax._handle.format_axes(self._ax._id, tick_label_size_y=fs_pt)

    set_size = set_fontsize

    def get_fontsize(self) -> Any:
        return self._fontsize

    get_size = get_fontsize

    def update(self, props: Mapping[str, Any]) -> None:
        for k, v in props.items():
            setter = getattr(self, f"set_{k}", None)
            if callable(setter):
                setter(v)

    def set(self, **kwargs: Any) -> None:
        self.update(kwargs)

    def get_window_extent(self, renderer: Any = None) -> _Bbox:
        return _Bbox.from_bounds(0.0, 0.0, max(6.0, 6.0 * len(self._text)), 10.0)

    def __str__(self) -> str:
        return self._text

    def __repr__(self) -> str:
        return f"Text({self._text!r})"

    def __eq__(self, other: Any) -> bool:
        if isinstance(other, _TickLabelProxy):
            return self._text == other._text
        if isinstance(other, str):
            return self._text == other
        return NotImplemented


class _TextProxy:
    """Lightweight text artist proxy stored in `Axes.texts`."""

    def __init__(
        self,
        text: str,
        position: tuple[float, float] = (0.0, 0.0),
        fontfamily: Any = None,
        fontname: str | None = None,
        visible: bool = True,
    ) -> None:
        self._text = str(text)
        self._position = (float(position[0]), float(position[1]))
        if isinstance(fontfamily, (list, tuple)):
            self._fontfamily = [str(f) for f in fontfamily]
        elif fontfamily is not None:
            self._fontfamily = [str(fontfamily)]
        else:
            self._fontfamily = [str(fontname)] if fontname else ["sans-serif"]
        self._fontname = str(fontname) if fontname else self._fontfamily[0]
        self._visible = bool(visible)
        self._rotation: Any = 0.0
        self._ha: str = "center"
        self._va: str = "baseline"
        self._color: Any = None
        self._fontsize: Any = 8.5
        self._fontweight: Any = "normal"

    def get_text(self) -> str:
        return self._text

    def set_text(self, s: Any) -> None:
        self._text = str(s)

    def get_fontfamily(self) -> list[str]:
        return list(self._fontfamily)

    def get_fontname(self) -> str:
        return self._fontname

    def get_position(self) -> tuple[float, float]:
        return self._position

    def get_visible(self) -> bool:
        return self._visible

    def set_visible(self, b: bool) -> None:
        self._visible = bool(b)

    def get_children(self) -> list[Any]:
        return []

    def set_rotation(self, angle: Any) -> None:
        self._rotation = angle

    def get_rotation(self) -> Any:
        return self._rotation

    def set_horizontalalignment(self, ha: str) -> None:
        self._ha = str(ha)

    set_ha = set_horizontalalignment

    def get_horizontalalignment(self) -> str:
        return self._ha

    get_ha = get_horizontalalignment

    def set_verticalalignment(self, va: str) -> None:
        self._va = str(va)

    set_va = set_verticalalignment

    def get_verticalalignment(self) -> str:
        return self._va

    get_va = get_verticalalignment

    def set_fontweight(self, weight: Any) -> None:
        self._fontweight = weight

    set_weight = set_fontweight

    def get_fontweight(self) -> Any:
        return self._fontweight

    get_weight = get_fontweight

    def set_color(self, color: Any) -> None:
        self._color = color

    def get_color(self) -> Any:
        return self._color

    def set_fontsize(self, size: Any) -> None:
        self._fontsize = size

    set_size = set_fontsize

    def get_fontsize(self) -> Any:
        return self._fontsize

    get_size = get_fontsize

    def update(self, props: Mapping[str, Any]) -> None:
        for k, v in props.items():
            setter = getattr(self, f"set_{k}", None)
            if callable(setter):
                setter(v)

    def set(self, **kwargs: Any) -> None:
        self.update(kwargs)

    def get_window_extent(self, renderer: Any = None) -> _Bbox:
        return _Bbox.from_bounds(0.0, 0.0, max(6.0, 6.0 * len(self._text)), 10.0)

    def __str__(self) -> str:
        return self._text

    def __repr__(self) -> str:
        return f"Text({self._position[0]}, {self._position[1]}, {self._text!r})"


class _AxisLabelProxy:
    """Lightweight axis label proxy returned by `ax.xaxis.get_label()` / `ax.yaxis.get_label()`."""

    def __init__(self, ax: Axes, which: str) -> None:
        self._ax = ax
        self._which = which

    def get_text(self) -> str:
        return self._ax.get_xlabel() if self._which == "x" else self._ax.get_ylabel()

    def set_text(self, s: Any) -> None:
        if self._which == "x":
            self._ax.set_xlabel(str(s))
        else:
            self._ax.set_ylabel(str(s))

    def get_visible(self) -> bool:
        return bool(
            self._ax._xlabel_visible if self._which == "x" else self._ax._ylabel_visible
        )

    def set_visible(self, b: bool) -> None:
        if self._which == "x":
            self._ax._xlabel_visible = bool(b)
        else:
            self._ax._ylabel_visible = bool(b)

    def __str__(self) -> str:
        return self.get_text()

    def __repr__(self) -> str:
        return f"Text({self.get_text()!r})"


class _GeoFormatterProxy:
    """Lightweight DMS geographic coordinate formatter proxy for `gridlines_major.xformatter/yformatter`."""

    def __init__(self, axis: str = "lon", dms: bool = True) -> None:
        self._axis = axis
        self._dms = bool(dms)
        self._minute_symbol = "\u2032"
        self._second_symbol = "\u2033"

    def __call__(self, x: Any, pos: Any = None) -> str:
        val = float(x)
        if not np.isfinite(val):
            return ""
        if self._axis == "lon":
            # Normalize to [-180, 180]
            while val > 180.0:
                val -= 360.0
            while val < -180.0:
                val += 360.0
            hemi = (
                ""
                if abs(val) < 1e-9 or abs(abs(val) - 180.0) < 1e-9
                else ("E" if val > 0 else "W")
            )
        else:
            hemi = "" if abs(val) < 1e-9 else ("N" if val > 0 else "S")
        aval = abs(val)
        deg = int(math.floor(aval + 1e-9))
        rem_min = (aval - deg) * 60.0
        mins = int(math.floor(rem_min + 1e-7))
        rem_sec = (rem_min - mins) * 60.0
        secs = int(round(rem_sec))
        if secs >= 60:
            secs -= 60
            mins += 1
        if mins >= 60:
            mins -= 60
            deg += 1
        parts = [f"{deg}\u00b0"]
        if mins > 0 or secs > 0:
            parts.append(f"{mins}{self._minute_symbol}")
        if secs > 0:
            parts.append(f"{secs}{self._second_symbol}")
        parts.append(hemi)
        return "".join(parts)


class _GridlinerProxy:
    """Lightweight Cartopy-compatible gridliner proxy for `ax.gridlines_major` / `ax.gridlines_minor`."""

    def __init__(self, ax: Axes, *, minor: bool = False) -> None:
        self._ax = ax
        self._minor = bool(minor)
        self.top_labels: bool = False
        self.bottom_labels: bool = False
        self.left_labels: bool = False
        self.right_labels: bool = False
        self.xformatter: Any = _GeoFormatterProxy("lon", dms=True)
        self.yformatter: Any = _GeoFormatterProxy("lat", dms=True)
        self.xlabel_style: dict[str, Any] = {}
        self.ylabel_style: dict[str, Any] = {}
        self.xlocator: Any = None
        self.ylocator: Any = None


class _GeoModuleProxy:
    """Lightweight proxy exposed as `plotato.axes.geo` for `uplt.axes.geo.ccrs.*` compatibility."""

    @property
    def ccrs(self) -> Any:
        try:
            import cartopy.crs as _ccrs

            return _ccrs
        except Exception:

            class _FallbackCCRS:
                def __getattr__(self, name: str) -> Any:
                    return lambda *a, **kw: name.lower()

            return _FallbackCCRS()


geo = _GeoModuleProxy()


class _ExternalContext:
    """Context manager returned by `ax.external()`, matching UltraPlot's external-mode context."""

    def __init__(self, ax: Axes) -> None:
        self._ax = ax
        self._prev = False

    def __enter__(self) -> Axes:
        self._prev = self._ax._external
        self._ax._external = True
        return self._ax

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self._ax._external = self._prev


class _AxisProxy:
    """Lightweight Matplotlib-compatible `ax.xaxis` / `ax.yaxis` proxy."""

    def __init__(self, ax: Axes, which: str) -> None:
        self._ax = ax
        self._which = which  # "x" or "y"
        self._ticks_position = "bottom" if which == "x" else "left"
        self._label_position = "bottom" if which == "x" else "left"
        self._major_locator: Any = None
        self._minor_locator: Any = None
        self._major_formatter: Any = None
        self._minor_formatter: Any = None
        self._units: Any = None
        self._scale: str = "linear"
        self.converter: Any = None
        self._cat_map: dict[str, int] = {}
        self._label_proxy = _AxisLabelProxy(ax, which)

    def get_label(self) -> _AxisLabelProxy:
        return self._label_proxy

    def grid(
        self, visible: bool | None = None, which: str = "major", **kwargs: Any
    ) -> None:
        self._ax.grid(visible=visible, which=which, axis=self._which, **kwargs)

    def set_ticks(
        self, ticks: Any, labels: Any = None, *, minor: bool = False, **kwargs: Any
    ) -> list[Any]:
        tick_list = [float(v) for v in ticks] if ticks is not None else []
        str_labels = [str(s) for s in labels] if labels is not None else None
        if not minor:
            if self._which == "x":
                self._ax.format(xticks=tick_list, xticklabels=str_labels)
            else:
                self._ax.format(yticks=tick_list, yticklabels=str_labels)

        class _TickLabelProxy:
            def __init__(self, txt: str) -> None:
                self._txt = txt

            def get_text(self) -> str:
                return self._txt

            def set_text(self, s: str) -> None:
                self._txt = str(s)

            def get_window_extent(self, renderer: Any = None) -> _Bbox:
                return _Bbox.from_bounds(0.0, 0.0, max(6.0, 6.0 * len(self._txt)), 10.0)

            def get_size(self) -> float:
                return 8.5

            def get_fontsize(self) -> float:
                return 8.5

            def get_rotation(self) -> float:
                return 0.0

            def set_rotation(self, angle: float) -> None:
                pass

            def get_visible(self) -> bool:
                return True

        class _TickProxy:
            def __init__(self, val: Any, lbl: str) -> None:
                self._val = val
                self.label1 = _TickLabelProxy(lbl)
                self.label2 = _TickLabelProxy(lbl)

            def get_loc(self) -> Any:
                return self._val

        out_labels = (
            [str(s) for s in labels]
            if labels is not None
            else [str(v) for v in tick_list]
        )
        return [
            _TickProxy(v, out_labels[i] if i < len(out_labels) else str(v))
            for i, v in enumerate(tick_list)
        ]

    def set_ticklabels(
        self, labels: Any, *, minor: bool = False, **kwargs: Any
    ) -> list[Any]:
        lbl_list = [str(s) for s in labels] if labels is not None else []
        if not minor:
            if self._which == "x":
                self._ax.format(xticklabels=lbl_list)
            else:
                self._ax.format(yticklabels=lbl_list)
        return lbl_list

    def _sync_cat_ticks(self) -> None:
        if not self._cat_map:
            return
        ticks = [float(i) for i in self._cat_map.values()]
        lbls = list(self._cat_map.keys())
        if self._which == "x":
            self._ax.format(xticks=ticks, xticklabels=lbls)
        else:
            self._ax.format(yticks=ticks, yticklabels=lbls)

    def update_units(self, x: Any) -> bool:
        added = False
        try:
            if isinstance(x, str):
                if x not in self._cat_map:
                    self._cat_map[x] = len(self._cat_map)
                    added = True
                if added:
                    self._sync_cat_ticks()
                return True
            arr = np.asarray(x)
            if arr.dtype.kind in ("U", "S", "O") and arr.size > 0:
                flat = arr.ravel()
                if any(isinstance(v, str) for v in flat):
                    for v in flat:
                        if v is not None and not (
                            isinstance(v, float) and math.isnan(v)
                        ):
                            s = str(v)
                            if s not in self._cat_map:
                                self._cat_map[s] = len(self._cat_map)
                                added = True
            if added:
                self._sync_cat_ticks()
        except Exception:
            pass
        return True

    def convert_units(self, x: Any) -> Any:
        try:
            if isinstance(x, str):
                if x not in self._cat_map:
                    self._cat_map[x] = len(self._cat_map)
                return float(self._cat_map[x])
            arr = np.asarray(x)
            if arr.dtype.kind in ("U", "S", "O") and arr.size > 0:
                flat = arr.ravel()
                if any(isinstance(v, str) for v in flat):
                    out = []
                    for v in flat:
                        if v is None or (isinstance(v, float) and math.isnan(v)):
                            out.append(float("nan"))
                        else:
                            s = str(v)
                            if s not in self._cat_map:
                                self._cat_map[s] = len(self._cat_map)
                            out.append(float(self._cat_map[s]))
                    return np.asarray(out, dtype=np.float64).reshape(arr.shape)
        except Exception:
            pass
        return x

    def have_units(self) -> bool:
        return self._units is not None

    def set_units(self, u: Any) -> None:
        self._units = u

    def get_units(self) -> Any:
        return self._units

    def get_scale(self) -> str:
        return self._scale

    def set_scale(self, value: str, **kwargs: Any) -> None:
        self._scale = str(value)
        if self._which == "x":
            self._ax.format(xscale=value)
        else:
            self._ax.format(yscale=value)

    def get_major_locator(self) -> Any:
        return self._major_locator

    def get_minor_locator(self) -> Any:
        return self._minor_locator

    def get_major_formatter(self) -> Any:
        return self._major_formatter

    def get_minor_formatter(self) -> Any:
        return self._minor_formatter

    def get_view_interval(self) -> tuple[float, float]:
        return self._ax.get_xlim() if self._which == "x" else self._ax.get_ylim()

    def set_view_interval(self, vmin: float, vmax: float, ignore: bool = False) -> None:
        if self._which == "x":
            self._ax.set_xlim(vmin, vmax)
        else:
            self._ax.set_ylim(vmin, vmax)

    def set_inverted(self, inverted: bool) -> None:
        if self._which == "x":
            self._ax.format(xreverse=bool(inverted))
        else:
            self._ax.format(yreverse=bool(inverted))

    def get_inverted(self) -> bool:
        return bool(self._ax._invert_x if self._which == "x" else self._ax._invert_y)

    def get_transform(self) -> Any:
        class _IdentityAxisTransform:
            def transform(self, values: Any) -> Any:
                try:
                    return np.asarray(values, dtype=np.float64)
                except (ValueError, TypeError):
                    return np.asarray(values)

            def inverted(self) -> Any:
                return self

        return _IdentityAxisTransform()

    def set_major_locator(self, locator: Any) -> None:
        self._major_locator = locator
        if self._which == "x":
            self._ax.format(xlocator=locator)
        else:
            self._ax.format(ylocator=locator)

    def set_minor_locator(self, locator: Any) -> None:
        self._minor_locator = locator
        if self._which == "x":
            self._ax.format(xminorlocator=locator)
        else:
            self._ax.format(yminorlocator=locator)

    def set_major_formatter(self, formatter: Any) -> None:
        self._major_formatter = formatter
        if self._which == "x":
            self._ax.format(xformatter=formatter)
        else:
            self._ax.format(yformatter=formatter)

    def set_minor_formatter(self, formatter: Any) -> None:
        self._minor_formatter = formatter

    def get_label_text(self) -> str:
        return self._ax.get_xlabel() if self._which == "x" else self._ax.get_ylabel()

    def set_label_text(self, label: str, **kwargs: Any) -> None:
        if self._which == "x":
            self._ax.set_xlabel(label)
        else:
            self._ax.set_ylabel(label)

    def get_ticklocs(self, minor: bool = False) -> np.ndarray:
        return (
            self._ax.get_xticks(minor=minor)
            if self._which == "x"
            else self._ax.get_yticks(minor=minor)
        )

    def get_major_ticks(self) -> list[_TickLabelProxy]:
        return (
            self._ax.get_xticklabels()
            if self._which == "x"
            else self._ax.get_yticklabels()
        )

    def get_minor_ticks(self) -> list[_TickLabelProxy]:
        return []

    def get_ticklabels(self, minor: bool = False) -> list[_TickLabelProxy]:
        return (
            self._ax.get_xticklabels(minor=minor)
            if self._which == "x"
            else self._ax.get_yticklabels(minor=minor)
        )

    def set_ticks_position(self, position: str) -> None:
        self._ticks_position = str(position)
        if self._which == "x":
            self._ax.format(xtickloc=position)
        else:
            self._ax.format(ytickloc=position)

    def ticks_position(self, position: str | None = None) -> str:
        if position is not None:
            self.set_ticks_position(position)
        return self._ticks_position

    def get_ticks_position(self) -> str:
        return self._ticks_position

    def set_label_position(self, position: str) -> None:
        self._label_position = str(position)

    def get_label_position(self) -> str:
        return self._label_position


def _normalize_spine_loc_for_rust(loc: Any) -> str | None:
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


def _normalize_tick_side_for_rust(loc: Any, axis: str) -> str | None:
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


def _normalize_tick_loc_for_rust(loc: Any, axis: str) -> str | None:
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


class Mappable:
    """Color-mapped artist handle returned by `imshow`, `pcolormesh`, `contour`, `contourf`, `scatter`, and `plot_surface`."""

    def __init__(
        self,
        colormap: str,
        vmin: float,
        vmax: float,
        axes_id: int,
        *,
        levels: list[float] | None = None,
        norm: Any = None,
        extend: str | None = None,
        cbar_label: str | None = None,
        array: Any = None,
        edgecolors: Any = None,
        sizes: Any = None,
    ) -> None:
        self.colormap = str(colormap)
        self.vmin = float(vmin)
        self.vmax = float(vmax)
        self.axes_id = int(axes_id)
        self.levels: list[float] | None = list(levels) if levels is not None else None
        self.norm: Any = norm
        self.extend: str | None = extend
        self.cbar_label: str | None = cbar_label
        self._array = None if array is None else np.asarray(array)
        self._edgecolors = edgecolors
        self._sizes = sizes
        self._path_effects: list[Any] = []
        self._bound_colorbars: list[tuple[Any, bool, bool, bool, bool]] = []

    def _bind_colorbar(
        self,
        proxy: Any,
        *,
        explicit_cmap: bool = False,
        explicit_vmin: bool = False,
        explicit_vmax: bool = False,
        explicit_norm: bool = False,
    ) -> None:
        self._bound_colorbars.append(
            (proxy, explicit_cmap, explicit_vmin, explicit_vmax, explicit_norm)
        )

    def _sync_bound_colorbars(self) -> None:
        if self.norm is not None:
            norm_spec: Any = _unwrap_plotato_spec(self.norm)
            slot_norm: Any = norm_spec
        elif self.levels is not None and len(self.levels) >= 2:
            norm_spec = ("boundary", [float(v) for v in self.levels])
            slot_norm = norm_spec
        else:
            norm_spec = "linear"
            slot_norm = None
        for proxy, exp_cmap, exp_vmin, exp_vmax, exp_norm in self._bound_colorbars:
            if getattr(proxy, "_cb_id", None) is not None:
                proxy._fig._handle.update_colorbar_by_id(
                    proxy._cb_id,
                    vmin=None if exp_vmin else float(self.vmin),
                    vmax=None if exp_vmax else float(self.vmax),
                    colormap=None if exp_cmap else str(self.colormap),
                    norm=None if exp_norm else norm_spec,
                )
            elif getattr(proxy, "_slot_ref", None) is not None:
                kw = proxy._slot_ref.setdefault("kw", {})
                if not exp_vmin:
                    kw["vmin"] = float(self.vmin)
                if not exp_vmax:
                    kw["vmax"] = float(self.vmax)
                if not exp_cmap:
                    kw["colormap"] = str(self.colormap)
                if not exp_norm:
                    kw["norm"] = slot_norm

    @property
    def lines(self) -> list[Any]:
        return []

    def set_path_effects(self, path_effects: Any) -> Mappable:
        self._path_effects = list(path_effects) if path_effects is not None else []
        return self

    def get_path_effects(self) -> list[Any]:
        return list(self._path_effects)

    def get_cmap(self) -> Colormap:
        return Colormap(self.colormap)

    def get_clim(self) -> tuple[float, float]:
        return (self.vmin, self.vmax)

    def get_array(self) -> np.ndarray | None:
        return self._array

    def get_edgecolors(self) -> np.ndarray:
        if self._edgecolors is not None:
            return np.asarray(self._edgecolors)
        return np.empty((0, 4), dtype=np.float64)

    def get_sizes(self) -> np.ndarray:
        if self._sizes is None:
            return np.asarray([36.0], dtype=np.float64)
        arr = np.asarray(self._sizes, dtype=np.float64).ravel()
        return arr if arr.size > 0 else np.asarray([36.0], dtype=np.float64)

    def __repr__(self) -> str:
        return (
            f"Mappable(colormap={self.colormap!r}, vmin={self.vmin}, "
            f"vmax={self.vmax}, axes_id={self.axes_id})"
        )


def _finite_minmax(arr: Any) -> tuple[float, float]:
    np_arr = np.asarray(arr, dtype=np.float64)
    finite = np_arr[np.isfinite(np_arr)]
    if finite.size == 0:
        return 0.0, 1.0
    return float(np.min(finite)), float(np.max(finite))


def _parse_mpl_fmt(fmt: str) -> tuple[str | None, str | None, str | None]:
    """Parse a Matplotlib shorthand format string like `'ro--'` or `'C0'` into `(color, marker, linestyle)`."""
    if not fmt:
        return None, None, None
    s = fmt.strip()
    if not s or s.lower() == "none":
        return None, None, "none"
    linestyle = None
    for ls in ("-.", "--", ":", "-"):
        if ls in s:
            linestyle = ls
            s = s.replace(ls, "", 1)
            break
    color = None
    marker = None
    # Handle Matplotlib cycle shorthand like 'C0', 'C1', ...
    import re as _re

    m_cn = _re.search(r"C(\d+)", s)
    if m_cn:
        try:
            idx = int(m_cn.group(1))
            color = Cycle(rc["cycle"]).color_at(idx)
        except Exception:
            color = f"C{m_cn.group(1)}"
        s = s[: m_cn.start()] + s[m_cn.end() :]
    color_chars = set("rgbcmykw")
    marker_map = {
        "o": "o",
        ".": ".",
        ",": ",",
        "s": "s",
        "^": "^",
        "v": "v",
        "<": "<",
        ">": ">",
        "1": "1",
        "2": "2",
        "3": "3",
        "4": "4",
        "8": "8",
        "D": "D",
        "d": "d",
        "+": "+",
        "x": "x",
        "X": "X",
        "*": "*",
        "p": "p",
        "P": "P",
        "h": "h",
        "H": "H",
        "|": "|",
        "_": "_",
    }
    for ch in s:
        if color is None and ch in color_chars:
            color = ch
        elif marker is None and ch in marker_map:
            marker = marker_map[ch]
    return color, marker, linestyle


def _normalize_linestyle_and_dashes(
    linestyle: Any,
    dashes: Any = None,
) -> tuple[str | None, list[float] | None, float | None]:
    """Normalize Matplotlib ``linestyle`` / ``ls`` / ``dashes`` into
    ``(linestyle_str, dash_pattern, dash_offset)``.
    """
    dash_pattern: list[float] | None = None
    dash_offset: float | None = None
    ls_out: str | None = None

    if isinstance(linestyle, (tuple, list)):
        if len(linestyle) == 2 and (
            linestyle[1] is None or isinstance(linestyle[1], (tuple, list, np.ndarray))
        ):
            off_raw, seq_raw = linestyle
            if seq_raw is None or len(seq_raw) == 0:
                ls_out = "-"
            else:
                dash_offset = 0.0 if off_raw is None else float(off_raw)
                dash_pattern = [float(v) for v in seq_raw]
                ls_out = "-"
        elif len(linestyle) == 0:
            ls_out = "-"
        else:
            dash_offset = 0.0
            dash_pattern = [float(v) for v in linestyle]
            ls_out = "-"
    elif linestyle is not None:
        ls_out = str(linestyle)

    if dashes is not None:
        if isinstance(dashes, (tuple, list, np.ndarray)):
            seq = list(dashes)
            if len(seq) == 0 or all(v is None for v in seq):
                ls_out = "-"
                dash_pattern = None
                dash_offset = None
            elif len(seq) == 2 and isinstance(seq[1], (tuple, list, np.ndarray)):
                dash_offset = 0.0 if seq[0] is None else float(seq[0])
                dash_pattern = [float(v) for v in seq[1]]
                ls_out = "-"
            else:
                dash_offset = 0.0
                dash_pattern = [float(v) for v in seq]
                ls_out = "-"

    return ls_out, dash_pattern, dash_offset


def _centers_to_edges(centers: np.ndarray) -> np.ndarray:
    """Convert 1D cell center coordinates of length N to edge coordinates of length N + 1."""
    c = np.asarray(centers, dtype=np.float64)
    n = c.size
    if n == 0:
        return np.array([0.0, 1.0], dtype=np.float64)
    if n == 1:
        return np.array([c[0] - 0.5, c[0] + 0.5], dtype=np.float64)
    mids = 0.5 * (c[:-1] + c[1:])
    first = c[0] - 0.5 * (c[1] - c[0])
    last = c[-1] + 0.5 * (c[-1] - c[-2])
    return np.concatenate(([first], mids, [last]))


def _find_axes_layout_entry(
    layout: dict[str, Any], axes_id: int
) -> dict[str, Any] | None:
    def _search(ax_layout: dict[str, Any]) -> dict[str, Any] | None:
        if int(ax_layout.get("axes_id", -1)) == axes_id:
            return ax_layout
        for panel in ax_layout.get("panels", ()):
            found = _search(panel["axes"])
            if found is not None:
                return found
        for inset in ax_layout.get("insets", ()):
            found = _search(inset["axes"])
            if found is not None:
                return found
        return None

    for ax_layout in layout.get("axes", ()):
        found = _search(ax_layout)
        if found is not None:
            return found
    return None


def _compute_nice_ticks(
    lo: float, hi: float, target_count: int = 6
) -> tuple[list[float], float]:
    if not (math.isfinite(lo) and math.isfinite(hi)):
        return [0.0, 1.0], 1.0
    if lo > hi:
        lo, hi = hi, lo
    span = hi - lo
    if span <= 1e-15 * max(1.0, abs(lo), abs(hi)):
        return [lo], 1.0
    raw_step = span / max(1, target_count - 1)
    mag = 10.0 ** math.floor(math.log10(raw_step))
    norm = raw_step / mag
    if norm <= 1.0:
        mult = 1.0
    elif norm <= 2.0:
        mult = 2.0
    elif norm <= 2.5:
        mult = 2.5
    elif norm <= 5.0:
        mult = 5.0
    else:
        mult = 10.0
    step = mult * mag
    eps = 1e-9 * span
    k_start = math.ceil((lo - eps) / step)
    k_end = math.floor((hi + eps) / step)
    ticks = [k * step for k in range(k_start, k_end + 1)]
    if not ticks:
        ticks = [lo, hi]
    return ticks, step


def _format_nice_tick(val: float, step: float) -> str:
    if abs(val) < 1e-12 * max(1.0, abs(step)):
        val = 0.0
    if val == 0.0:
        return "0"
    if abs(val) >= 1e5 or abs(val) < 1e-3:
        return f"{val:.4g}"
    if step > 0.0 and math.isfinite(step):
        exp = math.floor(math.log10(step))
        decimals = max(0, -exp)
        norm = step / (10.0**exp)
        if abs(norm - 2.5) < 0.15:
            decimals += 1
        s = f"{val:.{decimals}f}"
        if "." in s:
            s = s.rstrip("0").rstrip(".")
        return s
    return f"{val:g}"


class Axes:
    """Single 2D or 3D subplot axes wrapping a `FigureHandle` axes slot."""

    def __init__(
        self,
        figure: Any,
        handle: Any,
        axes_id: int,
        is_3d: bool = False,
    ) -> None:
        self._figure = figure
        self._handle = handle
        self._id = int(axes_id)
        self._is_3d = bool(is_3d)
        self._is_ternary: bool = False
        self._ternary_cfg: dict[str, Any] = {}
        self._last_mappable: Mappable | None = None
        self._invert_x = False
        self._invert_y = False
        self._auto_inverted_x: bool = False
        self._auto_inverted_y: bool = False
        self._seen_non_decreasing_x: bool = False
        self._seen_non_decreasing_y: bool = False
        self._user_xlim: bool = False
        self._user_ylim: bool = False
        self._user_invert_x: bool = False
        self._user_invert_y: bool = False
        self._user_aspect: bool = False
        self._is_datetime_x: bool = False
        self._is_datetime_y: bool = False
        self._x_unit: Any = None
        self._y_unit: Any = None
        self._data_insets: list[tuple[Axes, tuple[float, float, float, float]]] = []
        self._datashade_layers: list[dict[str, Any]] = []
        self._custom_arrows: list[dict[str, Any]] = []
        self._fancy_arrows: list[dict[str, Any]] = []
        self._insets: list[Axes] = []
        self._is_inset: bool = False
        self._call_cycle_state: tuple[Any, int] | None = None
        self._wcs_frame: str | None = None
        self._coords_proxy: WcsCoordsProxy | None = None
        self._yrotation: float | None = None
        self._format_meta: dict[str, Any] = {}
        self._tick_params_meta: dict[str, Any] = {}
        self._spine_offsets: dict[str, Any] = {}
        self._is_twin_x: bool = False
        self._is_twin_y: bool = False
        self._last_contour_data: tuple[Any, Any, Any, Any] | None = None
        self._last_tricontour_data: tuple[Any, ...] | None = None
        self._last_pie_data: dict[str, Any] | None = None
        self._last_legend_entries: list[dict[str, Any]] | None = None
        self._cmap_counter: int = 0
        self._registered_cmaps: dict[str, Colormap] = {}
        self._facecolor: str | None = None
        self._spines_proxy: dict[str, _SpineProxy] | None = None
        self._xaxis_proxy: _AxisProxy | None = None
        self._yaxis_proxy: _AxisProxy | None = None
        self._external: bool = False
        self._minorlocator: Any = None
        self._xticklen_pt: float = 4.0
        self._yticklen_pt: float = 4.0
        self._xtickwidth_pt: float = 0.8
        self._ytickwidth_pt: float = 0.8
        self.texts: list[_TextProxy] = []
        self.containers: list[Any] = []
        self.collections: list[Any] = []
        self.patches: list[Any] = []
        self.lines: list[Any] = []
        self._labeled_handles: list[_ArtistHandle] = []
        self._panel_dict: dict[str, list[Axes]] = {
            "left": [],
            "right": [],
            "top": [],
            "bottom": [],
        }
        self._panel_side: str | None = None
        self._panel_parent: Axes | None = None
        self._gridlines_major: _GridlinerProxy | None = None
        self._gridlines_minor: _GridlinerProxy | None = None
        self._gridliner_overrides: dict[str, bool] = {}
        self._xlabel_visible: bool = True
        self._ylabel_visible: bool = True
        if figure is not None and hasattr(figure, "_live_axes_wrappers"):
            figure._live_axes_wrappers.add(self)

    @property
    def figure(self) -> Any:
        return self._figure

    @property
    def number(self) -> int:
        if self._figure is not None and hasattr(self._figure, "_axes"):
            for idx, ax_item in enumerate(self._figure._axes):
                if ax_item is self or getattr(ax_item, "_id", None) == self._id:
                    return idx + 1
        return self._id + 1

    def __getitem__(self, key: Any) -> Axes:
        if key in (0, -1, (0, 0)):
            return self
        raise IndexError(f"Axes index out of range: {key!r}")

    def set(self, **kwargs: Any) -> Axes:
        """Matplotlib-compatible bulk property setter (`ax.set(xlabel=..., ylabel=..., ...)`)."""
        fmt_keys = {
            "xlabel",
            "ylabel",
            "zlabel",
            "title",
            "xlim",
            "ylim",
            "zlim",
            "xticks",
            "yticks",
            "xticklabels",
            "yticklabels",
            "xscale",
            "yscale",
            "aspect",
            "facecolor",
            "fc",
            "grid",
            "spines",
        }
        fmt_kw = {k: v for k, v in kwargs.items() if k in fmt_keys}
        if "fc" in fmt_kw and "facecolor" not in fmt_kw:
            fmt_kw["facecolor"] = fmt_kw.pop("fc")
        if fmt_kw:
            self.format(**fmt_kw)
        return self

    def add_artist(self, artist: Any) -> Any:
        """Render a Plotato or duck-typed Matplotlib artist onto this axes."""
        from .patches import draw_artist as _draw_artist

        _draw_artist(self, artist)
        return artist

    def add_collection(self, collection: Any, autolim: bool = True) -> Any:
        self.collections.append(collection)
        return collection

    def add_patch(self, patch: Any) -> Any:
        """Render a Plotato `Patch` (or duck-typed `matplotlib.patches.Patch`) onto this axes."""
        from .patches import draw_patch as _draw_patch

        self.patches.append(patch)
        _draw_patch(self, patch)
        return patch

    def add_line(self, line: Any) -> Any:
        """Render a `Line2D` artist onto this axes."""
        from .patches import draw_artist as _draw_artist

        self.lines.append(line)
        _draw_artist(self, line)
        return line

    def get_legend_handles_labels(self) -> tuple[list[Any], list[str]]:
        handles: list[Any] = []
        labels: list[str] = []
        seen: set[str] = set()
        for h in self._labeled_handles:
            lbl = h.get_label()
            if lbl and not lbl.startswith("_") and lbl not in seen:
                seen.add(lbl)
                handles.append(h)
                labels.append(lbl)
        return (handles, labels)

    def get_legend(self) -> Any:
        return None

    def autoscale_view(self, *args: Any, **kwargs: Any) -> None:
        return None

    def relim(self, *args: Any, **kwargs: Any) -> None:
        return None

    def set_autoscale_on(self, b: bool) -> None:
        return None

    def get_autoscale_on(self) -> bool:
        return True

    def findobj(self, match: Any = None, include_self: bool = True) -> list[Any]:
        texts = self.get_texts()
        if texts:
            return list(texts)
        return [_TextProxy("")]

    @property
    def legend_handles(self) -> list[Any]:
        return list(self._labeled_handles)

    def get_texts(self) -> list[_TextProxy]:
        """Return legend text proxies (compatible with `leg = ax.legend(); leg.get_texts()`)."""
        if self._last_legend_entries:
            out: list[_TextProxy] = []
            for ent in self._last_legend_entries:
                lbl = (
                    ent.get("label")
                    if isinstance(ent, dict)
                    else getattr(ent, "label", None)
                )
                if lbl:
                    out.append(_TextProxy(str(lbl)))
            if out:
                return out
        if self._labeled_handles:
            out_h: list[_TextProxy] = []
            seen_h: set[str] = set()
            for h in self._labeled_handles:
                lbl = h.get_label()
                if lbl and not lbl.startswith("_") and lbl not in seen_h:
                    seen_h.add(lbl)
                    out_h.append(_TextProxy(lbl))
            if out_h:
                return out_h
        # Fall back to series labels recorded in the Rust figure spec for this axes
        labels_out: list[_TextProxy] = []
        seen: set[str] = set()
        try:
            spec = json.loads(self._handle.to_json())
            for ax_item in spec.get("axes", ()):
                if int(ax_item.get("id", -1)) == self._id:
                    for ser in ax_item.get("series", ()):
                        if isinstance(ser, dict):
                            # Rust serializes enum variants as {VariantName: {..., label: ...}}
                            for v in ser.values():
                                if isinstance(v, dict):
                                    lbl = v.get("label")
                                    if (
                                        isinstance(lbl, str)
                                        and lbl
                                        and not lbl.startswith("_")
                                        and lbl not in seen
                                    ):
                                        seen.add(lbl)
                                        labels_out.append(_TextProxy(lbl))
                    break
        except Exception:
            pass
        return labels_out

    @property
    def spines(self) -> dict[str, _SpineProxy]:
        if self._spines_proxy is None:
            self._spines_proxy = {
                side: _SpineProxy(
                    self,
                    side,
                    visible=bool(rc.get(f"axes.spines.{side}", True)),
                )
                for side in ("top", "bottom", "left", "right")
            }
        return self._spines_proxy

    def _sync_spines_from_proxies(self) -> None:
        if self._spines_proxy is None:
            return
        vis = {k: bool(v.get_visible()) for k, v in self._spines_proxy.items()}
        try:
            self._handle.format_axes(self._id, spines=vis)
        except Exception:
            pass

    @property
    def xaxis(self) -> _AxisProxy:
        if self._xaxis_proxy is None:
            self._xaxis_proxy = _AxisProxy(self, "x")
        return self._xaxis_proxy

    @property
    def yaxis(self) -> _AxisProxy:
        if self._yaxis_proxy is None:
            self._yaxis_proxy = _AxisProxy(self, "y")
        return self._yaxis_proxy

    @property
    def sticky_edges(self) -> Any:
        if not hasattr(self, "_sticky_edges"):
            import types as _types

            self._sticky_edges = _types.SimpleNamespace(x=[], y=[])
        return self._sticky_edges

    @property
    def transData(self) -> Any:
        """Affine data-to-pixel transform proxy for Matplotlib/Seaborn compatibility."""
        ax = self

        class _DataTransformProxy:
            def __init__(self, target_ax: Axes, inverse: bool = False) -> None:
                self._ax = target_ax
                self._inverse = inverse

            def _bounds_and_box(
                self,
            ) -> tuple[float, float, float, float, float, float, float, float]:
                dpi = float(getattr(self._ax._figure, "dpi", 150.0))
                scale = dpi / 72.0
                try:
                    layout = json.loads(self._ax._figure._handle.layout_json())
                    for item in layout.get("axes", ()):
                        if item.get("axes_id") == self._ax._id:
                            pb = item.get("plot_box", {})
                            xb = item.get("x_bounds", [0.0, 1.0])
                            yb = item.get("y_bounds", [0.0, 1.0])
                            return (
                                float(xb[0]),
                                float(xb[1]),
                                float(yb[0]),
                                float(yb[1]),
                                float(pb.get("x", 0.0)) * scale,
                                float(pb.get("y", 0.0)) * scale,
                                max(1.0, float(pb.get("width", 200.0)) * scale),
                                max(1.0, float(pb.get("height", 150.0)) * scale),
                            )
                except Exception:
                    pass
                x0, x1 = self._ax.get_xlim()
                y0, y1 = self._ax.get_ylim()
                return (x0, x1, y0, y1, 0.0, 0.0, 300.0, 200.0)

            def transform(self, values: Any) -> np.ndarray:
                arr = np.asarray(values, dtype=float)
                x0, x1, y0, y1, bx, by, bw, bh = self._bounds_and_box()
                dx = (x1 - x0) if abs(x1 - x0) > 1e-12 else 1.0
                dy = (y1 - y0) if abs(y1 - y0) > 1e-12 else 1.0
                is_1d = arr.ndim == 1
                pts = arr.reshape(-1, 2) if not is_1d else arr.reshape(1, 2)
                out = np.empty_like(pts, dtype=float)
                if not self._inverse:
                    out[:, 0] = bx + ((pts[:, 0] - x0) / dx) * bw
                    out[:, 1] = by + ((pts[:, 1] - y0) / dy) * bh
                else:
                    out[:, 0] = x0 + ((pts[:, 0] - bx) / bw) * dx
                    out[:, 1] = y0 + ((pts[:, 1] - by) / bh) * dy
                return out[0] if is_1d else out

            def inverted(self) -> Any:
                return _DataTransformProxy(self._ax, inverse=not self._inverse)

        return _DataTransformProxy(ax)

    def get_window_extent(self, renderer: Any = None) -> _Bbox:
        """Return this axes' plot box in display pixels as a `_Bbox`."""
        dpi = float(getattr(self._figure, "dpi", 150.0))
        scale = dpi / 72.0
        try:
            layout = json.loads(self._figure._handle.layout_json())
            for item in layout.get("axes", ()):
                if item.get("axes_id") == self._id:
                    pb = item.get("plot_box", {})
                    return _Bbox.from_bounds(
                        float(pb.get("x", 0.0)) * scale,
                        float(pb.get("y", 0.0)) * scale,
                        max(1.0, float(pb.get("width", 200.0)) * scale),
                        max(1.0, float(pb.get("height", 150.0)) * scale),
                    )
        except Exception:
            pass
        return _Bbox.from_bounds(0.0, 0.0, 300.0, 200.0)

    @property
    def projection(self) -> str:
        try:
            proj = self._handle.axes_projection(self._id)
            if isinstance(proj, str):
                return proj
        except Exception:
            pass
        return "3d" if self._is_3d else "2d"

    @property
    def minorlocator(self) -> Any:
        return self._minorlocator

    @minorlocator.setter
    def minorlocator(self, value: Any) -> None:
        self._minorlocator = value

    @property
    def gridlines_major(self) -> _GridlinerProxy:
        if self._gridlines_major is None:
            self._gridlines_major = _GridlinerProxy(self, minor=False)
        return self._gridlines_major

    @property
    def gridlines_minor(self) -> _GridlinerProxy:
        if self._gridlines_minor is None:
            self._gridlines_minor = _GridlinerProxy(self, minor=True)
        return self._gridlines_minor

    def external(self, *args: Any, **kwargs: Any) -> _ExternalContext:
        """Context manager enabling UltraPlot-compatible external plotting mode on this axes."""
        return _ExternalContext(self)

    def get_external(self) -> bool:
        return self._external

    def set_external(self, value: bool = True) -> Axes:
        self._external = bool(value)
        return self

    def _is_geo_projection(self) -> bool:
        try:
            spec_doc = json.loads(self._handle.to_json())
            ax_d = self._find_ax_spec_in_doc(spec_doc, self._id)
            proj = ax_d.get("projection") if isinstance(ax_d, dict) else None
            return isinstance(proj, dict) and "Geo" in proj
        except Exception:
            pass
        p = self.projection
        return p not in (
            "2d",
            "twod",
            "3d",
            "threed",
            "polar",
            "cartesian",
            "rectilinear",
            "ternary",
            "taylor",
        )

    def _geo_projection_info(
        self,
    ) -> tuple[str, tuple[float, float] | None, tuple[float, float] | None]:
        """Return `(geo_projection_kind, lonlim, latlim)` from this axes' Rust spec."""
        try:
            spec_doc = json.loads(self._handle.to_json())
            ax_d = self._find_ax_spec_in_doc(spec_doc, self._id)
            proj = ax_d.get("projection") if isinstance(ax_d, dict) else None
            if isinstance(proj, dict) and "Geo" in proj:
                g = proj["Geo"]
                pk = g.get("projection", "Equirectangular")
                if isinstance(pk, dict) and pk:
                    kind = next(iter(pk.keys())).lower()
                else:
                    kind = str(pk).lower()
                ll = g.get("lonlim")
                la = g.get("latlim")
                lonlim = (
                    (float(ll[0]), float(ll[1]))
                    if (isinstance(ll, (list, tuple)) and len(ll) == 2)
                    else None
                )
                latlim = (
                    (float(la[0]), float(la[1]))
                    if (isinstance(la, (list, tuple)) and len(la) == 2)
                    else None
                )
                return (kind, lonlim, latlim)
        except Exception:
            pass
        return ("", None, None)

    def _border_flags(self) -> dict[str, bool]:
        """Compute whether this axes sits on the top/bottom/left/right outer border of its figure."""
        flags = {"top": True, "bottom": True, "left": True, "right": True}
        try:
            full_layout = json.loads(self._handle.layout_json())
        except Exception:
            return flags
        all_boxes: list[tuple[int, dict[str, float]]] = []
        for ax_lay in full_layout.get("axes", ()):
            pb = ax_lay.get("plot_box")
            if isinstance(pb, dict):
                all_boxes.append((int(ax_lay.get("axes_id", -1)), pb))
        my_box = None
        for aid, pb in all_boxes:
            if aid == self._id:
                my_box = pb
                break
        if my_box is None or len(all_boxes) <= 1:
            return flags
        mx0 = float(my_box["x"])
        my0 = float(my_box["y"])
        mx1 = mx0 + float(my_box["width"])
        my1 = my0 + float(my_box["height"])
        eps = 1.0
        for aid, pb in all_boxes:
            if aid == self._id:
                continue
            ox0 = float(pb["x"])
            oy0 = float(pb["y"])
            ox1 = ox0 + float(pb["width"])
            oy1 = oy0 + float(pb["height"])
            x_overlap = min(mx1, ox1) - max(mx0, ox0) > eps
            y_overlap = min(my1, oy1) - max(my0, oy0) > eps
            if x_overlap:
                if oy1 <= my0 + eps:
                    flags["top"] = False
                if oy0 >= my1 - eps:
                    flags["bottom"] = False
            if y_overlap:
                if ox1 <= mx0 + eps:
                    flags["left"] = False
                if ox0 >= mx1 - eps:
                    flags["right"] = False
        return flags

    def _get_size_inches(self) -> tuple[float, float]:
        """Return `(width_in, height_in)` of this axes' solved `plot_box` in inches."""
        try:
            full_layout = json.loads(self._handle.layout_json())
            ax_lay = _find_axes_layout_entry(full_layout, self._id)
            if ax_lay is not None and "plot_box" in ax_lay:
                pb = ax_lay["plot_box"]
                return (float(pb["width"]) / 72.0, float(pb["height"]) / 72.0)
        except Exception:
            pass
        return (4.0, 3.0)

    def _is_ticklabel_on(self, side: str) -> bool:
        """Return whether tick labels on `side` (`'labelleft'`/`'left'`, etc.) are visible."""
        key = str(side).strip().lower()
        norm_map = {
            "labelleft": "left",
            "left": "left",
            "l": "left",
            "labelright": "right",
            "right": "right",
            "r": "right",
            "labeltop": "top",
            "top": "top",
            "t": "top",
            "labelbottom": "bottom",
            "bottom": "bottom",
            "b": "bottom",
        }
        norm_side = norm_map.get(key, key)
        if norm_side in self._gridliner_overrides:
            return bool(self._gridliner_overrides[norm_side])
        if self._is_geo_projection() and self._gridlines_major is not None:
            attr = f"{norm_side}_labels"
            if hasattr(self._gridlines_major, attr):
                return bool(getattr(self._gridlines_major, attr))

        ax_lay: dict[str, Any] | None = None
        try:
            full_layout = json.loads(self._handle.layout_json())
            ax_lay = _find_axes_layout_entry(full_layout, self._id)
        except Exception:
            ax_lay = None

        def _parse_loc_sides(raw: Any, default_side: str) -> set[str]:
            if raw is None:
                return {default_side}
            if raw is False:
                return set()
            if raw is True:
                return {default_side}
            s = str(raw).strip().lower()
            if s in ("none", "neither", "off", "false", ""):
                return set()
            if s in ("both", "all"):
                return (
                    {"top", "bottom"}
                    if default_side in ("top", "bottom")
                    else {"left", "right"}
                )
            if s in ("t", "top"):
                return {"top"}
            if s in ("b", "bottom"):
                return {"bottom"}
            if s in ("l", "left"):
                return {"left"}
            if s in ("r", "right"):
                return {"right"}
            return {default_side}

        raw_xloc = self._format_meta.get(
            "xticklabelloc",
            self._format_meta.get(
                "xtickloc",
                ax_lay.get("x_tick_loc") if ax_lay is not None else None,
            ),
        )
        raw_yloc = self._format_meta.get(
            "yticklabelloc",
            self._format_meta.get(
                "ytickloc",
                ax_lay.get("y_tick_loc") if ax_lay is not None else None,
            ),
        )
        x_sides = _parse_loc_sides(raw_xloc, "bottom")
        y_sides = _parse_loc_sides(raw_yloc, "left")

        if norm_side in ("top", "bottom"):
            if norm_side not in x_sides:
                return False
            if norm_side == "bottom":
                return (
                    bool(ax_lay.get("show_x_ticklabels", True))
                    if ax_lay is not None
                    else True
                )
            # top
            if self._panel_dict.get("top"):
                return False
            if self._figure is not None and hasattr(self._figure, "_get_border_axes"):
                try:
                    top_border = self._figure._get_border_axes().get("top", ())
                    return any(
                        a is self or getattr(a, "_id", -1) == self._id
                        for a in top_border
                    )
                except Exception:
                    pass
            return self._border_flags().get("top", True)
        if norm_side in ("left", "right"):
            if norm_side not in y_sides:
                return False
            if norm_side == "left":
                return (
                    bool(ax_lay.get("show_y_ticklabels", True))
                    if ax_lay is not None
                    else True
                )
            # right
            if self._panel_dict.get("right"):
                return False
            if self._figure is not None and hasattr(self._figure, "_get_border_axes"):
                try:
                    right_border = self._figure._get_border_axes().get("right", ())
                    return any(
                        a is self or getattr(a, "_id", -1) == self._id
                        for a in right_border
                    )
                except Exception:
                    pass
            return self._border_flags().get("right", True)
        return False

    def _toggle_gridliner_labels(self, *args: Any, **kwargs: Any) -> None:
        """Update Geo gridliner label visibility flags (compatible with UltraPlot's CartopyAxes)."""
        gl = self.gridlines_major
        norm_map = {
            "labelleft": "left",
            "left": "left",
            "left_labels": "left",
            "labelright": "right",
            "right": "right",
            "right_labels": "right",
            "labeltop": "top",
            "top": "top",
            "top_labels": "top",
            "labelbottom": "bottom",
            "bottom": "bottom",
            "bottom_labels": "bottom",
        }
        for k, v in kwargs.items():
            side = norm_map.get(str(k).strip().lower())
            if side is not None and v is not None:
                bval = bool(v)
                self._gridliner_overrides[side] = bval
                setattr(gl, f"{side}_labels", bval)

    def coastlines(self, resolution: str = "110m", **kwargs: Any) -> Axes:
        """Draw geographic coastlines (Cartopy-compatible alias for `ax.format(coast=True)`)."""
        self.format(coast=True)
        return self

    def draw(self, renderer: Any = None) -> None:
        """Apply axis label sharing & geo gridliner synchronization on draw."""
        fig = self._figure
        if fig is None:
            return
        try:
            full_layout = json.loads(self._handle.layout_json())
            spec_doc = json.loads(self._handle.to_json())
        except Exception:
            return
        grid_cfg = spec_doc.get("grid", {}) if isinstance(spec_doc, dict) else {}
        share_x_lvl = int(grid_cfg.get("share_x_level", 0) or 0)
        share_y_lvl = int(grid_cfg.get("share_y_level", 0) or 0)
        ax_lay = _find_axes_layout_entry(full_layout, self._id)
        if ax_lay is not None:
            bflags = self._border_flags()
            show_x = bool(ax_lay.get("show_x_ticklabels", True))
            show_y = bool(ax_lay.get("show_y_ticklabels", True))
            hide_x_label = (not show_x) or (
                share_x_lvl >= 1 and not bflags.get("bottom", True)
            )
            hide_y_label = (not show_y) or (
                share_y_lvl >= 1 and not bflags.get("left", True)
            )
            self._xlabel_visible = not hide_x_label
            self._ylabel_visible = not hide_y_label
            # Propagate shared x/y labels across sibling axes in the same column/row
            # matching UltraPlot's share="labels" semantics.
            all_axes = list(getattr(fig, "_axes", ()))
            if len(all_axes) > 1:
                my_pb = ax_lay.get("plot_box", {})
                mx = float(my_pb.get("x", 0.0))
                my = float(my_pb.get("y", 0.0))
                if hide_x_label:
                    my_xl = self.get_xlabel()
                    if my_xl:
                        # Find bottom-most axes in same column
                        best_ax = None
                        best_y = -1e9
                        for other in all_axes:
                            o_lay = _find_axes_layout_entry(full_layout, other._id)
                            if o_lay is None:
                                continue
                            o_pb = o_lay.get("plot_box", {})
                            if abs(float(o_pb.get("x", -999.0)) - mx) < 5.0:
                                oy = float(o_pb.get("y", 0.0))
                                if oy > best_y:
                                    best_y = oy
                                    best_ax = other
                        if best_ax is not None and best_ax is not self:
                            best_ax.set_xlabel(my_xl)
                            best_ax._xlabel_visible = True
                if hide_y_label:
                    my_yl = self.get_ylabel()
                    if my_yl:
                        # Find left-most axes in same row
                        best_ax = None
                        best_x = 1e9
                        for other in all_axes:
                            o_lay = _find_axes_layout_entry(full_layout, other._id)
                            if o_lay is None:
                                continue
                            o_pb = o_lay.get("plot_box", {})
                            if abs(float(o_pb.get("y", -999.0)) - my) < 5.0:
                                ox = float(o_pb.get("x", 0.0))
                                if ox < best_x:
                                    best_x = ox
                                    best_ax = other
                        if best_ax is not None and best_ax is not self:
                            best_ax.set_ylabel(my_yl)
                            best_ax._ylabel_visible = True

    def __repr__(self) -> str:
        kind = "3D" if self._is_3d else "2D"
        return f"Axes(id={self._id}, projection={kind!r})"

    def _default_cmap(self) -> str:
        return resolve_cmap_name(rc["cmap"]) or "Fire"

    def _register_cmap(
        self,
        cmap: Any,
        cmap_kw: dict[str, Any] | None = None,
    ) -> str:
        """Resolve `cmap` (with optional `cmap_kw`) to a Rust colormap name, registering custom/sliced LUTs."""
        kw = dict(cmap_kw) if cmap_kw else None
        cm: Colormap | None = None
        if kw:
            base = cmap if cmap is not None else self._default_cmap()
            cm = Colormap(base, **kw)
        elif cmap is None:
            return self._default_cmap()
        elif isinstance(cmap, Colormap):
            cm = cmap
        elif isinstance(cmap, (list, tuple)):
            cm = Colormap(cmap)
        elif isinstance(cmap, str):
            s_cmap = cmap.strip()
            custom = _lookup_custom_cmap(s_cmap)
            if custom is not None:
                cm = custom
            else:
                resolved = resolve_cmap_name(s_cmap)
                # If s_cmap is a single color name (e.g. "indigo9", "red9") rather than
                # a registered colormap, build a monochromatic white->color colormap.
                if resolved is not None and resolved.lower() == s_cmap.lower():
                    try:
                        from .colors import _RUST_NAMED_CMAPS as _NAMED
                        from .colors import _split_cmap_suffixes

                        base_s, _, _ = _split_cmap_suffixes(s_cmap)
                        is_known = s_cmap.lower() in _NAMED or base_s.lower() in _NAMED
                    except Exception:
                        is_known = False
                    if not is_known:
                        try:
                            rgba = parse_color_rgba(s_cmap)
                            cm = Colormap(
                                ["#ffffff", rgba_to_hex(rgba, include_alpha=False)]
                            )
                        except Exception:
                            return resolved or self._default_cmap()
                    else:
                        return resolved
                else:
                    return resolved or self._default_cmap()
        elif callable(cmap) and (hasattr(cmap, "N") or hasattr(cmap, "_lut")):
            # Matplotlib Colormap (e.g. ListedColormap / LinearSegmentedColormap from Seaborn)
            xs = np.linspace(0.0, 1.0, 256)
            rgba_arr = np.asarray(cmap(xs), dtype=np.float64)
            if rgba_arr.ndim == 2 and rgba_arr.shape[1] in (3, 4):
                lut = np.empty((256, 4), dtype=np.uint8)
                lut[:, :3] = np.clip(np.round(rgba_arr[:, :3] * 255.0), 0, 255).astype(
                    np.uint8
                )
                if rgba_arr.shape[1] == 4:
                    lut[:, 3] = np.clip(
                        np.round(rgba_arr[:, 3] * 255.0), 0, 255
                    ).astype(np.uint8)
                else:
                    lut[:, 3] = 255
                self._cmap_counter += 1
                unique_name = f"__mp_cmap_{self._id}_{self._cmap_counter}"
                self._handle.register_colormap(unique_name, lut)
                self._registered_cmaps[unique_name] = Colormap(
                    [
                        (r / 255.0, g / 255.0, b / 255.0, a / 255.0)
                        for r, g, b, a in lut.tolist()
                    ]
                )
                return unique_name
            return (
                resolve_cmap_name(getattr(cmap, "name", None)) or self._default_cmap()
            )
        else:
            return resolve_cmap_name(cmap) or self._default_cmap()

        if cm.is_custom_or_sliced() or bool(kw):
            self._cmap_counter += 1
            unique_name = f"__mp_cmap_{self._id}_{self._cmap_counter}"
            self._handle.register_colormap(unique_name, cm.to_lut(256))
            self._registered_cmaps[unique_name] = cm
            return unique_name
        return resolve_cmap_name(cm) or self._default_cmap()

    @staticmethod
    def _find_ax_spec_in_doc(
        spec_doc: dict[str, Any], ax_id: int
    ) -> dict[str, Any] | None:
        def _walk(ax_dict: dict[str, Any]) -> dict[str, Any] | None:
            if int(ax_dict.get("id", -1)) == ax_id:
                return ax_dict
            for tw_k in ("twin_x", "twin_y"):
                tw = ax_dict.get(tw_k)
                if isinstance(tw, dict):
                    found = _walk(tw)
                    if found is not None:
                        return found
            for pan in ax_dict.get("panels", ()):
                if isinstance(pan, dict) and isinstance(pan.get("axes"), dict):
                    found = _walk(pan["axes"])
                    if found is not None:
                        return found
            for ins in ax_dict.get("insets", ()):
                if isinstance(ins, dict) and isinstance(ins.get("axes"), dict):
                    found = _walk(ins["axes"])
                    if found is not None:
                        return found
            return None

        for ax_d in spec_doc.get("axes", ()):
            if isinstance(ax_d, dict):
                found = _walk(ax_d)
                if found is not None:
                    return found
        return None

    def _current_series_count(self) -> int:
        try:
            return int(self._handle.axes_series_count(self._id))
        except Exception:
            return 0

    @staticmethod
    def _color_to_spec_rgba(
        c: Any, default_alpha: float = 1.0
    ) -> dict[str, float] | None:
        if c is None:
            return None
        if isinstance(c, dict) and all(k in c for k in ("r", "g", "b")):
            return {
                "r": float(c["r"]),
                "g": float(c["g"]),
                "b": float(c["b"]),
                "a": float(c.get("a", default_alpha)),
            }
        if isinstance(c, (tuple, list, np.ndarray)):
            arr = np.asarray(c, dtype=np.float64).ravel()
            if arr.size in (3, 4):
                r, g, b = float(arr[0]), float(arr[1]), float(arr[2])
                a = float(arr[3]) if arr.size == 4 else float(default_alpha)
                return {
                    "r": max(0.0, min(1.0, r)),
                    "g": max(0.0, min(1.0, g)),
                    "b": max(0.0, min(1.0, b)),
                    "a": max(0.0, min(1.0, a)),
                }
        if isinstance(c, str):
            try:
                r, g, b, a = parse_color_rgba(c)
                return {"r": float(r), "g": float(g), "b": float(b), "a": float(a)}
            except Exception:
                return None
        return None

    def _sync_artist_color(self, artist: _ArtistHandle, c: Any) -> None:
        rgba = self._color_to_spec_rgba(
            c, default_alpha=float(artist.alpha) if artist.alpha is not None else 1.0
        )
        if rgba is None:
            return
        try:
            idxs = getattr(artist, "_series_indices", None) or (
                [artist._series_idx] if artist._series_idx is not None else []
            )
            if not idxs:
                return
            self._handle.set_series_color(
                self._id,
                [int(i) for i in idxs],
                float(rgba["r"]),
                float(rgba["g"]),
                float(rgba["b"]),
                float(rgba["a"]),
            )
        except Exception:
            pass

    def _sync_artist_facecolors(self, artist: _ArtistHandle, c: Any) -> None:
        if c is None:
            return
        try:
            s_idx = artist._series_idx
            if s_idx is None:
                return
            rgba_list: list[tuple[float, float, float, float]] = []
            if isinstance(c, str):
                col_d = self._color_to_spec_rgba(c)
                if col_d is not None:
                    rgba_list = [
                        (
                            float(col_d["r"]),
                            float(col_d["g"]),
                            float(col_d["b"]),
                            float(col_d["a"]),
                        )
                    ]
            else:
                try:
                    c_arr = np.asarray(c, dtype=np.float64)
                    if c_arr.ndim == 1 and c_arr.size in (3, 4):
                        col_d = self._color_to_spec_rgba(c_arr)
                        if col_d is not None:
                            rgba_list = [
                                (
                                    float(col_d["r"]),
                                    float(col_d["g"]),
                                    float(col_d["b"]),
                                    float(col_d["a"]),
                                )
                            ]
                    elif c_arr.ndim == 2 and c_arr.shape[1] in (3, 4):
                        for row in c_arr:
                            col_d = self._color_to_spec_rgba(row)
                            if col_d is not None:
                                rgba_list.append(
                                    (
                                        float(col_d["r"]),
                                        float(col_d["g"]),
                                        float(col_d["b"]),
                                        float(col_d["a"]),
                                    )
                                )
                except Exception:
                    if isinstance(c, (list, tuple)):
                        for item in c:
                            col_d = self._color_to_spec_rgba(item)
                            if col_d is not None:
                                rgba_list.append(
                                    (
                                        float(col_d["r"]),
                                        float(col_d["g"]),
                                        float(col_d["b"]),
                                        float(col_d["a"]),
                                    )
                                )
            if not rgba_list:
                return

            cur_idxs = getattr(artist, "_series_indices", None)
            if len(rgba_list) == 1 and cur_idxs and len(cur_idxs) > 1:
                r, g, b, a = rgba_list[0]
                self._handle.set_series_color(
                    self._id, [int(i) for i in cur_idxs], r, g, b, a
                )
                return

            res = self._handle.set_scatter_facecolors(self._id, int(s_idx), rgba_list)
            if res is None:
                self._sync_artist_color(artist, c)
                return
            new_indices, split_masks = res
            artist._series_indices = list(new_indices)
            artist._split_masks = split_masks
        except Exception:
            pass

    def _sync_artist_sizes(self, artist: _ArtistHandle, s: Any) -> None:
        if s is None:
            return
        try:
            sz_arr = np.asarray(s, dtype=np.float64).ravel()
            if sz_arr.size == 0:
                return
            idxs = getattr(artist, "_series_indices", None) or (
                [artist._series_idx] if artist._series_idx is not None else []
            )
            if not idxs:
                return
            masks = getattr(artist, "_split_masks", None)
            self._handle.set_scatter_sizes(
                self._id,
                [int(i) for i in idxs],
                sz_arr,
                masks,
            )
        except Exception:
            pass

    def _sync_artist_offsets(self, artist: _ArtistHandle, offsets: np.ndarray) -> None:
        try:
            idxs = getattr(artist, "_series_indices", None) or (
                [artist._series_idx] if artist._series_idx is not None else []
            )
            if not idxs:
                return
            masks = getattr(artist, "_split_masks", None)
            self._handle.set_scatter_offsets(
                self._id,
                [int(i) for i in idxs],
                np.ascontiguousarray(offsets, dtype=np.float64),
                masks,
            )
        except Exception:
            pass

    def _resolve_call_cycle(
        self,
        cycle: Any = None,
        cycle_kw: dict[str, Any] | None = None,
    ) -> list[str] | None:
        if cycle is None and not cycle_kw:
            return None
        kw = dict(cycle_kw) if cycle_kw else {}
        if cycle is not None:
            c_obj = (
                Cycle(cycle, **kw) if (kw or not isinstance(cycle, Cycle)) else cycle
            )
        else:
            c_obj = Cycle(**kw)
        colors = c_obj.to_list()
        return colors if colors else None

    def _resolve_call_cycle_entries(
        self,
        cycle: Any = None,
        cycle_kw: dict[str, Any] | None = None,
        *,
        n_items: int = 1,
    ) -> tuple[list[dict[str, Any]], int] | None:
        """Resolve full property-cycle dicts (color, linestyle, marker, sizes, edgecolors, etc.)
        and maintain per-axes cursor across repeated 1D calls using the same (cycle, cycle_kw)."""
        if cycle is None and not cycle_kw:
            return None
        kw = dict(cycle_kw) if cycle_kw else {}
        # Build a stable cache key so sequential calls with the same cycle advance the cursor
        try:
            kw_key = tuple(sorted((k, repr(v)) for k, v in kw.items()))
        except Exception:
            kw_key = ()
        if isinstance(cycle, Cycle):
            cyc_key: Any = ("Cycle", id(cycle), tuple(cycle.to_list()))
        else:
            cyc_key = ("Spec", repr(cycle))
        sig = (cyc_key, kw_key)

        # When cycling a monochromatic / colormap string over N > 1 columns without explicit N, sample N colors
        build_kw = dict(kw)
        if (
            isinstance(cycle, str)
            and n_items > 1
            and "N" not in build_kw
            and "samples" not in build_kw
        ):
            try:
                base_c = Cycle(cycle)
                # Discrete palette cycles (e.g. '538', 'colorblind') keep their fixed colors;
                # continuous/monochromatic colormaps (e.g. 'black', 'Blues', 'viridis') sample N evenly.
                from .colors import _PALETTES as _MP_PALETTES

                if cycle.strip().lower() not in _MP_PALETTES:
                    build_kw["N"] = int(n_items)
            except Exception:
                pass

        # When passing an existing Cycle with left/right/N in cycle_kw (e.g. Cycle('Blues','Reds') + {'N':10,'left':0.3}),
        # resample the underlying colors with left/right slicing so index 0 isn't near-white.
        if isinstance(cycle, Cycle) and build_kw:
            left_v = build_kw.pop("left", None)
            right_v = build_kw.pop("right", None)
            n_req = build_kw.pop("N", build_kw.pop("samples", None))
            base_cols = cycle.to_list()
            if (left_v is not None or right_v is not None) and len(base_cols) >= 2:
                # Re-sample colors from [left, right] along each sub-ramp or across the palette
                l_f = float(left_v) if left_v is not None else 0.0
                r_f = float(right_v) if right_v is not None else 1.0
                n_out = int(n_req) if n_req is not None else len(base_cols)
                # Detect concatenated ramps (e.g. 6 Blues + 6 Reds) vs single ramp
                n_base = len(base_cols)
                if n_base >= 6 and n_base % 2 == 0:
                    half = n_base // 2
                    cm1 = Colormap(base_cols[:half])
                    cm2 = Colormap(base_cols[half:])
                    n1 = (n_out + 1) // 2
                    n2 = n_out - n1
                    cols1 = [
                        cm1.sample(float(t)) for t in np.linspace(l_f, r_f, max(1, n1))
                    ]
                    cols2 = (
                        [
                            cm2.sample(float(t))
                            for t in np.linspace(l_f, r_f, max(1, n2))
                        ]
                        if n2 > 0
                        else []
                    )
                    sampled = cols1 + cols2
                else:
                    cm = Colormap(base_cols)
                    sampled = [
                        cm.sample(float(t))
                        for t in np.linspace(l_f, r_f, max(1, n_out))
                    ]
                c_obj = Cycle(sampled, **build_kw)
            else:
                if n_req is not None:
                    build_kw["N"] = n_req
                c_obj = Cycle(cycle, **build_kw)
        elif cycle is not None:
            c_obj = (
                Cycle(cycle, **build_kw)
                if (build_kw or not isinstance(cycle, Cycle))
                else cycle
            )
        else:
            c_obj = Cycle(**build_kw)

        by_key = c_obj.by_key()
        if not by_key:
            return None
        lengths = [len(v) for v in by_key.values() if isinstance(v, (list, tuple))]
        n_cyc = max(lengths) if lengths else 0
        if n_cyc == 0:
            return None
        entries: list[dict[str, Any]] = []
        for i in range(n_cyc):
            ent: dict[str, Any] = {}
            for k, vals in by_key.items():
                if isinstance(vals, (list, tuple)) and len(vals) > 0:
                    ent[k] = vals[i % len(vals)]
            entries.append(ent)

        if self._call_cycle_state is not None and self._call_cycle_state[0] == sig:
            start_idx = self._call_cycle_state[1]
        else:
            start_idx = 0
        self._call_cycle_state = (sig, start_idx + max(1, int(n_items)))
        return (entries, start_idx)

    def _maybe_auto_reverse(
        self,
        x_arr: Any = None,
        y_arr: Any = None,
    ) -> None:
        """Auto-invert x and/or y axis only when all plotted series are strictly decreasing and not overridden."""
        if x_arr is not None:
            try:
                xv = _to_float_array(x_arr).ravel()
                xv = xv[np.isfinite(xv)]
                if xv.size >= 2:
                    is_strict_dec = bool(np.all(np.diff(xv) < 0.0))
                    if is_strict_dec:
                        if (
                            not self._seen_non_decreasing_x
                            and not self._user_xlim
                            and not self._user_invert_x
                            and not self._invert_x
                        ):
                            self._invert_x = True
                            self._auto_inverted_x = True
                            self._handle.format_axes(self._id, invert_x=True)
                    else:
                        self._seen_non_decreasing_x = True
                        if self._auto_inverted_x and not self._user_invert_x:
                            self._invert_x = False
                            self._auto_inverted_x = False
                            self._handle.format_axes(self._id, invert_x=False)
            except Exception:
                pass
        if y_arr is not None:
            try:
                yv = _to_float_array(y_arr).ravel()
                yv = yv[np.isfinite(yv)]
                if yv.size >= 2:
                    is_strict_dec = bool(np.all(np.diff(yv) < 0.0))
                    if is_strict_dec:
                        if (
                            not self._seen_non_decreasing_y
                            and not self._user_ylim
                            and not self._user_invert_y
                            and not self._invert_y
                        ):
                            self._invert_y = True
                            self._auto_inverted_y = True
                            self._handle.format_axes(self._id, invert_y=True)
                    else:
                        self._seen_non_decreasing_y = True
                        if self._auto_inverted_y and not self._user_invert_y:
                            self._invert_y = False
                            self._auto_inverted_y = False
                            self._handle.format_axes(self._id, invert_y=False)
            except Exception:
                pass

    def _convert_pint_axis(
        self, val: Any, axis: str, autoformat: bool
    ) -> tuple[Any, str | None]:
        """Convert a Pint Quantity to this axes' active unit (or record its unit on first use)."""
        if not _is_duck_pint_quantity(val):
            return val, None
        attr = "_x_unit" if axis == "x" else "_y_unit"
        active_unit = getattr(self, attr, None)
        if active_unit is None:
            setattr(self, attr, getattr(val, "units", None))
            lbl = _format_pint_label(val) if autoformat else None
            return val.magnitude, lbl
        # Convert subsequent series to the active axis unit
        converted = val
        if hasattr(val, "to"):
            try:
                converted = val.to(active_unit)
            except Exception:
                converted = val
        return converted.magnitude, None

    def _update_data_insets(self) -> None:
        """Recompute bounds_frac for any transform='data' insets when host xlim/ylim changes."""
        if not self._data_insets:
            return
        try:
            xlo, xhi = self.get_xlim()
            ylo, yhi = self.get_ylim()
            xspan = xhi - xlo if abs(xhi - xlo) > 1e-12 else 1.0
            yspan = yhi - ylo if abs(yhi - ylo) > 1e-12 else 1.0
            for ins_ax, (dbx, dby, dbw, dbh) in self._data_insets:
                bx = (dbx - xlo) / xspan
                by = (dby - ylo) / yspan
                bw = dbw / abs(xspan)
                bh = dbh / abs(yspan)
                bx = max(0.0, min(0.98, bx))
                by = max(0.0, min(0.98, by))
                bw = max(0.005, min(1.0 - bx, bw))
                bh = max(0.005, min(1.0 - by, bh))
                self._handle.set_inset_bounds(
                    self._id,
                    ins_ax._id,
                    [float(bx), float(by), float(bw), float(bh)],
                )
        except Exception:
            pass

    def _maybe_add_guides(
        self,
        mappable: Mappable | None = None,
        *,
        colorbar: Any = None,
        colorbar_kw: dict[str, Any] | None = None,
        legend: Any = None,
        legend_kw: dict[str, Any] | None = None,
    ) -> None:
        if colorbar is not None and colorbar is not False:
            cb_kw = dict(colorbar_kw) if colorbar_kw is not None else {}
            if isinstance(colorbar, str):
                cb_kw.setdefault("loc", colorbar)
            if mappable is not None and getattr(mappable, "extend", None) is not None:
                cb_kw.setdefault("extend", mappable.extend)
            if (
                mappable is not None
                and getattr(mappable, "cbar_label", None) is not None
            ):
                cb_kw.setdefault("label", mappable.cbar_label)
            self.colorbar(mappable, **cb_kw)
        if legend is not None and legend is not False:
            leg_kw = dict(legend_kw) if legend_kw is not None else {}
            if isinstance(legend, str):
                leg_kw.setdefault("loc", legend)
            self.legend(**leg_kw)

    def _record_mappable(
        self,
        values: Any,
        cmap: Any,
        vmin: float | None,
        vmax: float | None,
        *,
        cmap_kw: dict[str, Any] | None = None,
        levels: list[float] | None = None,
        norm: Any = None,
    ) -> Mappable:
        resolved_cmap = self._register_cmap(cmap, cmap_kw=cmap_kw)
        dmin, dmax = _finite_minmax(values)
        rmin = float(vmin) if vmin is not None else dmin
        rmax = float(vmax) if vmax is not None else dmax
        mappable = Mappable(
            resolved_cmap, rmin, rmax, self._id, levels=levels, norm=norm
        )
        self._last_mappable = mappable
        return mappable

    def _resolve_2d_style(
        self,
        values: Any,
        *,
        cmap: Any = None,
        colormap: Any = None,
        colors: Any = None,
        cmap_kw: dict[str, Any] | None = None,
        sequential: bool = False,
        cyclic: bool = False,
        diverging: bool | None = None,
        qualitative: bool = False,
        norm: Any = None,
        norm_kw: dict[str, Any] | None = None,
        levels: Any = None,
        values_centers: Any = None,
        discrete: bool | None = None,
        vmin: float | None = None,
        vmax: float | None = None,
        vcenter: float | None = None,
        robust: bool | float | tuple[float, float] | None = None,
        symmetric: bool = False,
        positive: bool = False,
        negative: bool = False,
        nozero: bool = False,
        extend: str | None = None,
        default_discrete: bool = False,
    ) -> Mappable:
        """Unified 2D colormap, bounds, norm, and discrete-levels pipeline."""
        if extend is not None and str(extend).strip().lower() not in _VALID_EXTEND:
            raise ValueError(
                f"extend must be one of {sorted(_VALID_EXTEND)}, got {extend!r}"
            )
        if norm is not None and vcenter is not None:
            raise ValueError("Cannot specify both 'norm' and 'vcenter'")

        raw_cmap = cmap if cmap is not None else colormap
        if raw_cmap is None and colors is not None:
            if isinstance(colors, str):
                raw_cmap = Colormap([colors, colors])
            elif isinstance(colors, (list, tuple, np.ndarray)):
                raw_cmap = Colormap(list(colors))

        eff_norm: Any = norm
        if eff_norm is not None and norm_kw:
            eff_norm = _resolve_norm(eff_norm, **norm_kw)
        elif eff_norm is not None and (
            isinstance(eff_norm, str) or not hasattr(eff_norm, "to_plotato_spec")
        ):
            # Coerce Matplotlib norms (e.g. `matplotlib.colors.BoundaryNorm`) and string names
            # early so explicit boundaries are preserved cleanly before level inference.
            if not isinstance(eff_norm, dict):
                eff_norm = _resolve_norm(eff_norm)

        # Extract any explicit discrete boundaries already encoded on `eff_norm`
        # (e.g. `BoundaryNorm`, `DiscreteNorm`, or `{"kind": "boundary", "boundaries": ...}`).
        norm_explicit_boundaries: list[float] | None = None
        if eff_norm is not None:
            raw_b = None
            if isinstance(eff_norm, dict) and str(eff_norm.get("kind", "")).lower() in (
                "boundary",
                "discrete",
            ):
                raw_b = eff_norm.get("boundaries")
            elif getattr(eff_norm, "kind", None) in ("boundary", "discrete"):
                raw_b = getattr(eff_norm, "boundaries", None)
                if raw_b is None:
                    raw_b = getattr(eff_norm, "levels", None)
            elif hasattr(eff_norm, "boundaries"):
                raw_b = getattr(eff_norm, "boundaries", None)
            if raw_b is not None:
                b_arr = np.asarray(raw_b, dtype=np.float64).ravel()
                b_arr = b_arr[np.isfinite(b_arr)]
                if b_arr.size >= 2:
                    norm_explicit_boundaries = b_arr.tolist()

        lo: float | None = float(vmin) if vmin is not None else None
        hi: float | None = float(vmax) if vmax is not None else None
        if eff_norm is not None:
            if lo is None and getattr(eff_norm, "vmin", None) is not None:
                lo = float(eff_norm.vmin)
            if hi is None and getattr(eff_norm, "vmax", None) is not None:
                hi = float(eff_norm.vmax)

        arr = np.asarray(values, dtype=np.float64)
        finite = arr[np.isfinite(arr)]
        if lo is None or hi is None:
            if finite.size == 0:
                auto_lo, auto_hi = 0.0, 1.0
            elif robust is not None and robust is not False:
                if robust is True:
                    pmin, pmax = 2.0, 98.0
                elif isinstance(robust, (tuple, list, np.ndarray)) and len(robust) == 2:
                    pmin, pmax = float(robust[0]), float(robust[1])
                else:
                    pct = float(robust)
                    if pct <= 50.0:
                        pmin, pmax = pct, 100.0 - pct
                    else:
                        tail = (100.0 - pct) * 0.5
                        pmin, pmax = tail, 100.0 - tail
                auto_lo = float(np.percentile(finite, pmin))
                auto_hi = float(np.percentile(finite, pmax))
            else:
                auto_lo = float(np.min(finite))
                auto_hi = float(np.max(finite))
            if lo is None:
                lo = auto_lo
            if hi is None:
                hi = auto_hi

        if raw_cmap is None:
            if cyclic:
                raw_cmap = "twilight"
            elif diverging is True:
                raw_cmap = rc.get("cmap.diverging", "BuRd")
            elif qualitative:
                raw_cmap = "tab10"
            elif sequential or diverging is False:
                raw_cmap = self._default_cmap()
            elif not positive and not negative and lo < 0.0 < hi:
                raw_cmap = rc.get("cmap.diverging", "BuRd")
        resolved_cmap = self._register_cmap(raw_cmap, cmap_kw=cmap_kw)

        if positive and vmin is None:
            lo = 0.0
        if negative and vmax is None:
            hi = 0.0
        if symmetric:
            m = max(abs(lo), abs(hi))
            lo, hi = -m, m

        if vcenter is not None and eff_norm is None:
            eff_norm = DivergingNorm(
                vcenter=float(vcenter), vmin=lo, vmax=hi, fair=True
            )
        elif (
            eff_norm is None
            and vcenter is None
            and not symmetric
            and not positive
            and not negative
            and lo < 0.0 < hi
            and _is_diverging_cmap(raw_cmap, resolved_cmap)
        ):
            eff_norm = DivergingNorm(vcenter=0.0, vmin=lo, vmax=hi, fair=True)

        resolved_levels: list[float] | None = None
        if values_centers is not None:
            vc_arr = np.asarray(values_centers, dtype=np.float64).ravel()
            edges = _compute_edges(vc_arr).tolist()
            if len(edges) >= 2:
                resolved_levels = [float(v) for v in edges]
        elif levels is not None:
            if isinstance(levels, (int, np.integer)):
                resolved_levels = _compute_nice_level_edges(lo, hi, int(levels))
            else:
                lvl_arr = np.asarray(levels, dtype=np.float64).ravel()
                lvl_arr = lvl_arr[np.isfinite(lvl_arr)]
                if lvl_arr.size >= 2:
                    resolved_levels = lvl_arr.tolist()
        elif norm_explicit_boundaries is not None:
            resolved_levels = list(norm_explicit_boundaries)
        elif discrete is True or (discrete is None and default_discrete):
            n_target = 10
            if isinstance(raw_cmap, Colormap):
                if raw_cmap.discrete is not None:
                    n_target = max(2, int(raw_cmap.discrete))
                elif (
                    getattr(raw_cmap, "listmode", None) != "discrete"
                    and not raw_cmap._is_builtin
                    and 2 <= len(raw_cmap._stops) <= 16
                ):
                    n_target = len(raw_cmap._stops)
            resolved_levels = _compute_nice_level_edges(lo, hi, n_target)

        if nozero and resolved_levels is not None:
            filtered = [v for v in resolved_levels if abs(v) > 1e-12]
            if len(filtered) >= 2:
                resolved_levels = filtered

        if resolved_levels is not None and len(resolved_levels) >= 2:
            if vmin is None and not symmetric:
                lo = resolved_levels[0]
            if vmax is None and not symmetric:
                hi = resolved_levels[-1]
            if isinstance(eff_norm, DivergingNorm):
                if vmin is None and not symmetric:
                    eff_norm.vmin = lo
                if vmax is None and not symmetric:
                    eff_norm.vmax = hi
            if (
                isinstance(raw_cmap, Colormap)
                and getattr(raw_cmap, "listmode", None) == "discrete"
            ):
                n_bins = max(1, len(resolved_levels) - 1)
                self._cmap_counter += 1
                unique_disc = f"__mp_disc_{self._id}_{self._cmap_counter}"
                disc_lut = raw_cmap.to_discrete_cyclic_lut(n_bins, 256)
                self._handle.register_colormap(unique_disc, disc_lut)
                self._registered_cmaps[unique_disc] = Colormap(
                    [
                        (r / 255.0, g / 255.0, b / 255.0, a / 255.0)
                        for r, g, b, a in disc_lut
                    ]
                )
                resolved_cmap = unique_disc
            if discrete is not False and (
                discrete is True
                or default_discrete
                or levels is not None
                or values_centers is not None
            ):
                if getattr(eff_norm, "kind", None) not in ("boundary", "discrete"):
                    eff_norm = DiscreteNorm(resolved_levels, norm=eff_norm)

        if eff_norm is not None:
            self._handle.format_axes(
                self._id, color_norm=_unwrap_plotato_spec(eff_norm)
            )

        mappable = Mappable(
            resolved_cmap,
            float(lo),
            float(hi),
            self._id,
            levels=resolved_levels,
            norm=eff_norm,
            extend=extend,
        )
        self._last_mappable = mappable
        return mappable

    def _annotate_2d_cells(
        self,
        arr: np.ndarray,
        x_centers: np.ndarray,
        y_centers: np.ndarray,
        mappable: Mappable,
        *,
        alpha: float = 1.0,
        fmt: Any = None,
        default_fontsize: float = 7.5,
        labels: Any = True,
        labels_kw: Mapping[str, Any] | None = None,
    ) -> None:
        """Emit per-cell numeric labels on 2D plots with automatic dark/light contrast."""
        from .tickers import SimpleFormatter

        kw = dict(labels_kw) if labels_kw is not None else {}
        explicit_color = kw.pop("color", kw.pop("c", None))
        eff_fmt = kw.pop("fmt", fmt)
        if eff_fmt is None and isinstance(labels, str):
            eff_fmt = labels
        elif eff_fmt is None and callable(labels):
            eff_fmt = labels
        default_formatter = (
            SimpleFormatter(precision=2, zerotrim=True) if eff_fmt is None else None
        )
        eff_fs = kw.pop("fontsize", kw.pop("size", default_fontsize))
        eff_ha = kw.pop("ha", kw.pop("horizontalalignment", "center"))
        eff_va = kw.pop("va", kw.pop("verticalalignment", "center"))

        cm: Colormap | None = None
        u_arr: np.ndarray | None = None
        bg_rgb = (1.0, 1.0, 1.0)
        if explicit_color is None:
            cm = self._registered_cmaps.get(mappable.colormap)
            if cm is None:
                cm = Colormap(mappable.colormap)
            u_arr = _plot_types._eval_norm_array(
                arr, mappable.vmin, mappable.vmax, mappable.norm
            )
            if self._facecolor is not None:
                try:
                    fr, fg, fb, _ = parse_color_rgba(self._facecolor)
                    bg_rgb = (fr, fg, fb)
                except Exception:
                    bg_rgb = (1.0, 1.0, 1.0)
            elif self._figure is not None:
                theme_name = str(getattr(self._figure, "_theme", "")).strip().lower()
                if theme_name == "dark":
                    bg_rgb = (0.11, 0.12, 0.14)

        eff_alpha = max(0.0, min(1.0, float(alpha)))
        nrows, ncols = arr.shape
        for r in range(nrows):
            yc = float(y_centers[r])
            for c in range(ncols):
                val = float(arr[r, c])
                if not np.isfinite(val):
                    continue
                if explicit_color is not None:
                    txt_col = explicit_color
                else:
                    assert cm is not None and u_arr is not None
                    rgba = cm.sample_rgba(float(u_arr[r, c]))
                    a_blend = max(0.0, min(1.0, float(rgba[3]) * eff_alpha))
                    rr = rgba[0] * a_blend + bg_rgb[0] * (1.0 - a_blend)
                    gg = rgba[1] * a_blend + bg_rgb[1] * (1.0 - a_blend)
                    bb = rgba[2] * a_blend + bg_rgb[2] * (1.0 - a_blend)
                    luma = 0.2126 * rr + 0.7152 * gg + 0.0722 * bb
                    txt_col = "#ffffff" if luma < 0.45 else "#111827"

                if default_formatter is not None:
                    txt = default_formatter(val)
                elif callable(eff_fmt):
                    txt = str(eff_fmt(val))
                elif "%" in str(eff_fmt):
                    txt = str(eff_fmt) % val
                else:
                    txt = format(val, str(eff_fmt))

                self.text(
                    float(x_centers[c]),
                    yc,
                    txt,
                    color=txt_col,
                    fontsize=eff_fs,
                    ha=eff_ha,
                    va=eff_va,
                    **kw,
                )

    def _draw_2d_stat_reduction(
        self,
        x_num: np.ndarray,
        y_2d: np.ndarray,
        *,
        means: bool,
        medians: bool,
        barstds: Any,
        boxstds: Any,
        shadestds: Any,
        fadestds: Any,
        barpctiles: Any,
        boxpctiles: Any,
        shadepctiles: Any,
        fadepctiles: Any,
        color: str | None,
        alpha: float,
        zorder: int | None,
    ) -> np.ndarray:
        """Compute 2D column-wise mean/median and draw requested std/percentile envelopes and bars."""
        if y_2d.shape[0] == x_num.size:
            data_mat = y_2d
            axis = 1
        elif y_2d.shape[1] == x_num.size:
            data_mat = y_2d
            axis = 0
        else:
            data_mat = y_2d
            axis = 1

        use_median = bool(medians) or (
            not means
            and any(
                v is not None and v is not False
                for v in (barpctiles, boxpctiles, shadepctiles, fadepctiles)
            )
        )
        center = (
            np.nanmedian(data_mat, axis=axis)
            if use_median
            else np.nanmean(data_mat, axis=axis)
        )
        std = (
            np.nanstd(data_mat, axis=axis)
            if any(
                v is not None and v is not False
                for v in (barstds, boxstds, shadestds, fadestds)
            )
            else None
        )

        # Back-to-front: fade -> shade -> bar -> box
        if fadestds is not None and fadestds is not False and std is not None:
            s_lo, s_hi = _parse_std_spec(fadestds, (-3.0, 3.0))
            self.fill_between(
                x_num,
                center + s_lo * std,
                center + s_hi * std,
                color=color,
                alpha=0.15,
                zorder=zorder,
            )
        if fadepctiles is not None and fadepctiles is not False:
            p_lo, p_hi = _parse_pctile_spec(fadepctiles, (10.0, 90.0))
            lo_arr, hi_arr = np.nanpercentile(data_mat, [p_lo, p_hi], axis=axis)
            self.fill_between(
                x_num, lo_arr, hi_arr, color=color, alpha=0.15, zorder=zorder
            )

        if shadestds is not None and shadestds is not False and std is not None:
            s_lo, s_hi = _parse_std_spec(shadestds, (-1.0, 1.0))
            self.fill_between(
                x_num,
                center + s_lo * std,
                center + s_hi * std,
                color=color,
                alpha=0.35,
                zorder=zorder,
            )
        if shadepctiles is not None and shadepctiles is not False:
            p_lo, p_hi = _parse_pctile_spec(shadepctiles, (25.0, 75.0))
            lo_arr, hi_arr = np.nanpercentile(data_mat, [p_lo, p_hi], axis=axis)
            self.fill_between(
                x_num, lo_arr, hi_arr, color=color, alpha=0.35, zorder=zorder
            )

        if barstds is not None and barstds is not False and std is not None:
            s_lo, s_hi = _parse_std_spec(barstds, (-3.0, 3.0))
            lo_err = np.abs(s_lo * std)
            hi_err = np.abs(s_hi * std)
            self.errorbar(
                x_num,
                center,
                yerr=np.vstack([lo_err, hi_err]),
                color=color,
                linewidth=1.0,
                capsize=2.5,
                marker=None,
                alpha=float(alpha),
                zorder=zorder,
            )
        if barpctiles is not None and barpctiles is not False:
            p_lo, p_hi = _parse_pctile_spec(barpctiles, (0.0, 100.0))
            lo_arr, hi_arr = np.nanpercentile(data_mat, [p_lo, p_hi], axis=axis)
            self.errorbar(
                x_num,
                center,
                yerr=np.vstack(
                    [np.maximum(0.0, center - lo_arr), np.maximum(0.0, hi_arr - center)]
                ),
                color=color,
                linewidth=1.0,
                capsize=2.5,
                marker=None,
                alpha=float(alpha),
                zorder=zorder,
            )

        if boxstds is not None and boxstds is not False and std is not None:
            s_lo, s_hi = _parse_std_spec(boxstds, (-1.0, 1.0))
            lo_err = np.abs(s_lo * std)
            hi_err = np.abs(s_hi * std)
            self.errorbar(
                x_num,
                center,
                yerr=np.vstack([lo_err, hi_err]),
                color=color,
                linewidth=3.5,
                capsize=0.0,
                marker=None,
                alpha=float(alpha),
                zorder=zorder,
            )
        if boxpctiles is not None and boxpctiles is not False:
            p_lo, p_hi = _parse_pctile_spec(boxpctiles, (25.0, 75.0))
            lo_arr, hi_arr = np.nanpercentile(data_mat, [p_lo, p_hi], axis=axis)
            self.errorbar(
                x_num,
                center,
                yerr=np.vstack(
                    [np.maximum(0.0, center - lo_arr), np.maximum(0.0, hi_arr - center)]
                ),
                color=color,
                linewidth=3.5,
                capsize=0.0,
                marker=None,
                alpha=float(alpha),
                zorder=zorder,
            )

        return np.asarray(center, dtype=np.float64)

    def _apply_norm_and_bounds(
        self,
        norm: Any,
        vmin: float | None,
        vmax: float | None,
    ) -> tuple[float | None, float | None]:
        if norm is not None:
            resolved_norm = _unwrap_plotato_spec(norm)
            self._handle.format_axes(self._id, color_norm=resolved_norm)
            if vmin is None:
                norm_vmin = getattr(norm, "vmin", None)
                if norm_vmin is not None:
                    vmin = float(norm_vmin)
            if vmax is None:
                norm_vmax = getattr(norm, "vmax", None)
                if norm_vmax is not None:
                    vmax = float(norm_vmax)
        return vmin, vmax

    def _apply_auto_axis_types(
        self,
        x_labels: list[str] | None,
        y_labels: list[str] | None,
        x_dt: bool,
        y_dt: bool,
    ) -> None:
        kwargs: dict[str, Any] = {}
        if x_labels:
            kwargs["xticks"] = list(range(len(x_labels)))
            kwargs["xticklabels"] = x_labels
        if y_labels:
            kwargs["yticks"] = list(range(len(y_labels)))
            kwargs["yticklabels"] = y_labels
        if x_dt:
            self._is_datetime_x = True
            kwargs["xscale"] = "datetime"
        if y_dt:
            self._is_datetime_y = True
            kwargs["yscale"] = "datetime"
        if kwargs:
            self._handle.format_axes(self._id, **kwargs)

    def _apply_temporal_x_ticks(
        self,
        raw_x: Any,
        x_num: np.ndarray,
        is_std_dt: bool,
    ) -> None:
        """Compute clean calendar tick labels & auto-rotation for `cftime` and `datetime` X arrays."""
        if raw_x is None or isinstance(raw_x, str):
            return
        from . import tickers as _mp_tickers

        is_cf = (
            _mp_data.is_cftime_array(raw_x)
            if hasattr(_mp_data, "is_cftime_array")
            else False
        )
        is_dt = bool(is_std_dt) or (
            _mp_data.is_datetime_array(raw_x)
            if hasattr(_mp_data, "is_datetime_array")
            else False
        )
        if not (is_cf or is_dt):
            return
        if is_dt:
            self._is_datetime_x = True
            if not is_cf:
                dt_fmt_kw: dict[str, Any] = {"xscale": "datetime"}
                if (
                    not self._user_xlim
                    and "xmargin" not in self._format_meta
                    and "margin_x" not in self._format_meta
                ):
                    dt_fmt_kw["margin_x"] = 0.0
                self._handle.format_axes(self._id, **dt_fmt_kw)
                return

        explicit_fmt: str | None = None
        if self._xaxis_proxy is not None:
            maj_fmt = getattr(self._xaxis_proxy, "_major_formatter", None)
            if maj_fmt is not None:
                cand_fmt = getattr(maj_fmt, "fmt", None)
                if isinstance(cand_fmt, str) and cand_fmt:
                    explicit_fmt = cand_fmt

        tick_pos: list[float] = []
        tick_lbls: list[str] = []
        rec_rot: float = 0.0
        compute_fn = getattr(_mp_tickers, "compute_datetime_axis_ticks", None)
        if callable(compute_fn):
            try:
                tick_pos, tick_lbls, rec_rot = compute_fn(
                    raw_x, x_num, fmt=explicit_fmt
                )
            except Exception:
                tick_pos, tick_lbls, rec_rot = [], [], 0.0

        if not tick_pos or not tick_lbls:
            # Self-contained fallback if tickers helper is absent or returned empty
            x_arr = np.asarray(x_num, dtype=np.float64).ravel()
            raw_arr = np.asarray(raw_x).ravel()
            if x_arr.size > 0 and raw_arr.size == x_arr.size:
                n_pick = min(6, x_arr.size)
                idxs = np.unique(np.linspace(0, x_arr.size - 1, n_pick, dtype=int))
                for i in idxs:
                    val_i = float(x_arr[i])
                    if not math.isfinite(val_i):
                        continue
                    obj = raw_arr[i]
                    if hasattr(obj, "strftime"):
                        lbl_i = obj.strftime(explicit_fmt or "%Y-%m-%d")
                    else:
                        lbl_i = str(obj)[:10]
                    tick_pos.append(val_i)
                    tick_lbls.append(lbl_i)
                max_len = max((len(s) for s in tick_lbls), default=0)
                if len(tick_lbls) * max_len >= 28:
                    rec_rot = 45.0

        if not tick_pos or not tick_lbls:
            return

        dt_fmt_kw: dict[str, Any] = {
            "xticks": tick_pos,
            "xticklabels": tick_lbls,
        }
        if is_dt:
            dt_fmt_kw["xscale"] = "datetime"
        user_rotated = (
            "xrotation" in self._format_meta or "tick_rotation_x" in self._format_meta
        )
        if not user_rotated:
            max_len = max((len(s) for s in tick_lbls), default=0)
            if rec_rot > 0.0:
                dt_fmt_kw["tick_rotation_x"] = float(rec_rot)
            elif len(tick_lbls) >= 2 and len(tick_lbls) * max_len >= 28:
                dt_fmt_kw["tick_rotation_x"] = 45.0
        if (
            not self._user_xlim
            and "xmargin" not in self._format_meta
            and "margin_x" not in self._format_meta
        ):
            dt_fmt_kw["margin_x"] = 0.0

        self._format_meta["xticklabels"] = list(tick_lbls)
        self._handle.format_axes(self._id, **dt_fmt_kw)

    # ------------------------------------------------------------------
    # 2D Plotting Methods
    # ------------------------------------------------------------------

    def _emit_line_or_negpos(
        self,
        x_num: np.ndarray,
        y_num: np.ndarray,
        *,
        label: str | None,
        color: str | None,
        linewidth: float | None,
        linestyle: str | None,
        marker: str | None,
        markersize: float | None,
        markerfacecolor: str | None = None,
        markeredgecolor: str | None = None,
        markeredgewidth: float | None = None,
        dash_pattern: list[float] | None = None,
        dash_offset: float | None = None,
        capstyle: str | None = None,
        alpha: float,
        step: str | None,
        zorder: int | None,
        negpos: bool,
        negcolor: str | None,
        poscolor: str | None,
    ) -> None:
        x_arr = _to_float_array(x_num).ravel()
        y_arr = _to_float_array(y_num).ravel()
        valid = np.isfinite(x_arr) & np.isfinite(y_arr)
        if not negpos:
            if x_arr.size > 0 and not np.all(valid):
                runs = finite_runs(valid)
                if not runs:
                    self._handle.add_line(
                        self._id,
                        np.empty(0, dtype=np.float64),
                        np.empty(0, dtype=np.float64),
                        label=label,
                        color=color,
                        linewidth=linewidth,
                        linestyle=linestyle,
                        marker=marker,
                        markersize=markersize,
                        markerfacecolor=markerfacecolor,
                        markeredgecolor=markeredgecolor,
                        markeredgewidth=markeredgewidth,
                        dash_pattern=dash_pattern,
                        dash_offset=dash_offset,
                        capstyle=capstyle,
                        alpha=alpha,
                        step=step,
                        zorder=zorder,
                    )
                    return
                seg_color = (
                    color
                    if color is not None
                    else self._handle.next_cycle_color(self._id)
                )
                for idx_r, (s_idx, e_idx) in enumerate(runs):
                    self._handle.add_line(
                        self._id,
                        x_arr[s_idx:e_idx],
                        y_arr[s_idx:e_idx],
                        label=label if idx_r == 0 else None,
                        color=seg_color,
                        linewidth=linewidth,
                        linestyle=linestyle,
                        marker=marker,
                        markersize=markersize,
                        markerfacecolor=markerfacecolor,
                        markeredgecolor=markeredgecolor,
                        markeredgewidth=markeredgewidth,
                        dash_pattern=dash_pattern,
                        dash_offset=dash_offset,
                        capstyle=capstyle,
                        alpha=alpha,
                        step=step,
                        zorder=zorder,
                    )
                return
            self._handle.add_line(
                self._id,
                x_arr,
                y_arr,
                label=label,
                color=color,
                linewidth=linewidth,
                linestyle=linestyle,
                marker=marker,
                markersize=markersize,
                markerfacecolor=markerfacecolor,
                markeredgecolor=markeredgecolor,
                markeredgewidth=markeredgewidth,
                dash_pattern=dash_pattern,
                dash_offset=dash_offset,
                capstyle=capstyle,
                alpha=alpha,
                step=step,
                zorder=zorder,
            )
            return

        pos_col = poscolor if poscolor is not None else "#1f77b4"
        neg_col = negcolor if negcolor is not None else "#d62728"
        labeled = False
        for s_idx, e_idx in finite_runs(valid):
            if e_idx - s_idx == 1:
                seg_col = pos_col if y_arr[s_idx] >= 0.0 else neg_col
                self._handle.add_line(
                    self._id,
                    x_arr[s_idx:e_idx],
                    y_arr[s_idx:e_idx],
                    label=label if not labeled else None,
                    color=seg_col,
                    linewidth=linewidth,
                    linestyle=linestyle,
                    marker=marker,
                    markersize=markersize,
                    markerfacecolor=markerfacecolor,
                    markeredgecolor=markeredgecolor,
                    markeredgewidth=markeredgewidth,
                    dash_pattern=dash_pattern,
                    dash_offset=dash_offset,
                    capstyle=capstyle,
                    alpha=alpha,
                    step=step,
                    zorder=zorder,
                )
                labeled = True
                continue
            pos_segs, neg_segs = split_negpos_runs(
                x_arr[s_idx:e_idx],
                y_arr[s_idx:e_idx],
                np.zeros(e_idx - s_idx, dtype=np.float64),
            )
            for xs, ys, _ in pos_segs:
                self._handle.add_line(
                    self._id,
                    xs,
                    ys,
                    label=label if not labeled else None,
                    color=pos_col,
                    linewidth=linewidth,
                    linestyle=linestyle,
                    marker=marker,
                    markersize=markersize,
                    markerfacecolor=markerfacecolor,
                    markeredgecolor=markeredgecolor,
                    markeredgewidth=markeredgewidth,
                    dash_pattern=dash_pattern,
                    dash_offset=dash_offset,
                    capstyle=capstyle,
                    alpha=alpha,
                    step=step,
                    zorder=zorder,
                )
                labeled = True
            for xs, ys, _ in neg_segs:
                self._handle.add_line(
                    self._id,
                    xs,
                    ys,
                    label=label if not labeled else None,
                    color=neg_col,
                    linewidth=linewidth,
                    linestyle=linestyle,
                    marker=marker,
                    markersize=markersize,
                    markerfacecolor=markerfacecolor,
                    markeredgecolor=markeredgecolor,
                    markeredgewidth=markeredgewidth,
                    dash_pattern=dash_pattern,
                    dash_offset=dash_offset,
                    capstyle=capstyle,
                    alpha=alpha,
                    step=step,
                    zorder=zorder,
                )
                labeled = True

    def _apply_autoformat_labels(
        self,
        auto_xlabel: str | None,
        auto_ylabel: str | None,
    ) -> None:
        if auto_xlabel is None and auto_ylabel is None:
            return
        cur_xlabel: str | None = None
        cur_ylabel: str | None = None
        try:
            cur_xlabel, cur_ylabel = self._handle.axes_labels(self._id)
        except Exception:
            pass
        fmt_kw: dict[str, Any] = {}
        if auto_xlabel is not None and not cur_xlabel:
            fmt_kw["xlabel"] = auto_xlabel
        if auto_ylabel is not None and not cur_ylabel:
            fmt_kw["ylabel"] = auto_ylabel
        if fmt_kw:
            self.format(**fmt_kw)

    def plot(
        self,
        *args: Any,
        data: Any = None,
        x: Any = None,
        y: Any = None,
        hue: Any = None,
        by: Any = None,
        label: Any = None,
        labels: Any = None,
        color: str | None = None,
        c: str | None = None,
        linewidth: float | None = None,
        lw: float | None = None,
        linestyle: Any = None,
        ls: Any = None,
        dashes: Any = None,
        solid_capstyle: str | None = None,
        dash_capstyle: str | None = None,
        marker: str | None = None,
        markersize: float | None = None,
        ms: float | None = None,
        mec: str | None = None,
        markeredgecolor: str | None = None,
        mfc: str | None = None,
        markerfacecolor: str | None = None,
        mew: float | None = None,
        markeredgewidth: float | None = None,
        alpha: float = 1.0,
        step: str | None = None,
        drawstyle: str | None = None,
        transform: Any = None,
        zorder: int | None = None,
        negpos: bool = False,
        negcolor: str | None = None,
        poscolor: str | None = None,
        autoformat: bool | None = None,
        means: bool = False,
        medians: bool = False,
        mean: bool = False,
        median: bool = False,
        barstds: Any = None,
        boxstds: Any = None,
        shadestds: Any = None,
        fadestds: Any = None,
        barpctiles: Any = None,
        boxpctiles: Any = None,
        shadepctiles: Any = None,
        fadepctiles: Any = None,
        cycle: Any = None,
        cycle_kw: dict[str, Any] | None = None,
        inbounds: bool | None = None,
        colorbar: Any = None,
        colorbar_kw: dict[str, Any] | None = None,
        legend: Any = None,
        legend_kw: dict[str, Any] | None = None,
        rasterize: bool = False,
        **extra_kwargs: Any,
    ) -> _ArtistList | Mappable:
        """Plot 2D lines and/or markers with UltraPlot cycling, ``data=``/``hue=``, and uncertainty bands.

        Parameters
        ----------
        *args : array-like or str
            ``(y,)``, ``(x, y)``, ``(x, y, fmt)``, or repeated ``(x1, y1, fmt1, ...)`` groups.
        data : DataFrame, Dataset, or mapping, optional
            Tabular or xarray container referenced by ``x``, ``y``, and ``hue``/``by`` keys.
        color, linewidth, linestyle, marker, alpha : Any, optional
            Line and marker styling (aliases ``c``, ``lw``, ``ls``, ``ms``).
        label, labels : str or sequence of str, optional
            Legend entry label(s).
        rasterize : bool, default False
            When ``True``, delegate to :meth:`datashade` with ``kind="lines"`` for
            high-speed pure-Rust raster aggregation of millions of line segments.

        Returns
        -------
        _ArtistList or Mappable
            List-like handle collection of the plotted line artist(s), or a ``Mappable``
            when ``rasterize=True``.

        Example
        -------
        >>> fig, ax = plt.subplots()
        >>> ax.plot([0, 1, 2], [0, 1, 4], color="#1f77b4", label="quadratic")
        """
        if zorder is not None and not isinstance(zorder, bool):
            zorder = round(float(zorder))
        if inbounds:
            self._handle.format_axes(self._id, inbounds=True)
        if rasterize:
            ds_cmap = extra_kwargs.pop("cmap", extra_kwargs.pop("colormap", "viridis"))
            ds_values = extra_kwargs.pop("values", None)
            ds_agg = extra_kwargs.pop(
                "agg", "mean" if ds_values is not None else "count"
            )
            ds_how = extra_kwargs.pop("how", None)
            ds_nx = extra_kwargs.pop("nx", None)
            ds_ny = extra_kwargs.pop("ny", None)
            ds_bins = extra_kwargs.pop("bins", None)
            ds_res = extra_kwargs.pop("resolution", None)
            ds_xlim = extra_kwargs.pop("xlim", None)
            ds_ylim = extra_kwargs.pop("ylim", None)
            ds_vmin = extra_kwargs.pop("vmin", None)
            ds_vmax = extra_kwargs.pop("vmax", None)
            ds_norm = extra_kwargs.pop("norm", None)
            ds_spread = extra_kwargs.pop("spread", 0)
            ds_dynspread = extra_kwargs.pop("dynspread", False)
            ds_min_alpha = extra_kwargs.pop("min_alpha", 0.15)
            if extra_kwargs:
                unknown = ", ".join(sorted(extra_kwargs))
                raise TypeError(
                    f"plot(..., rasterize=True) got unexpected keyword argument(s): {unknown}"
                )

            raw_ds_values = ds_values
            groups_xy: list[tuple[Any, Any]] = []
            groups_v: list[np.ndarray] | None = None

            if hue is not None or by is not None:
                rx_h, ry_h = x, y
                if len(args) == 1 and ry_h is None:
                    ry_h = args[0]
                elif len(args) >= 2:
                    if rx_h is None:
                        rx_h = args[0]
                    if ry_h is None:
                        ry_h = args[1]
                grouped = extract_grouped_hue(
                    data=data,
                    x=rx_h,
                    y=ry_h,
                    hue=hue,
                    by=by,
                    include_indices=True,
                    values=raw_ds_values,
                )
                has_per_group_values = bool(grouped) and all(
                    gdict.get("values") is not None for _, gdict in grouped
                )
                v_all_arr: np.ndarray | None = None
                if raw_ds_values is not None and not has_per_group_values:
                    ds_values = extract_1d_values(
                        data=data, key_or_values=raw_ds_values
                    )
                    v_all_arr = np.asarray(ds_values, dtype=np.float64).ravel()
                    has_all_indices = all(
                        gdict.get("indices") is not None for _, gdict in grouped
                    )
                    if has_all_indices:
                        total_grouped_rows = sum(
                            int(gdict["indices"].size)
                            for _, gdict in grouped
                            if gdict.get("indices") is not None
                        )
                        if v_all_arr.shape[0] != total_grouped_rows:
                            raise ValueError(
                                f"values length ({v_all_arr.shape[0]}) does not match data length ({total_grouped_rows})"
                            )
                if raw_ds_values is not None:
                    groups_v = []
                for _gname, gdict in grouped:
                    gx_g = gdict.get("x")
                    gy_g = gdict.get("y")
                    if gy_g is None:
                        continue
                    gy_arr = np.asarray(gy_g, dtype=np.float64).ravel()
                    gx_arr = (
                        np.arange(gy_arr.shape[0], dtype=np.float64)
                        if gx_g is None
                        else np.asarray(gx_g, dtype=np.float64).ravel()
                    )
                    groups_xy.append((gx_arr, gy_arr))
                    if groups_v is not None:
                        gv_g = gdict.get("values")
                        if gv_g is not None:
                            gv_arr = np.asarray(gv_g, dtype=np.float64).ravel()
                            if gv_arr.shape[0] != gy_arr.shape[0]:
                                raise ValueError(
                                    f"values length ({gv_arr.shape[0]}) does not match group length ({gy_arr.shape[0]})"
                                )
                            groups_v.append(gv_arr)
                        elif v_all_arr is not None:
                            idx_arr = gdict.get("indices")
                            if idx_arr is not None and (
                                idx_arr.size == 0
                                or int(np.max(idx_arr)) < v_all_arr.shape[0]
                            ):
                                groups_v.append(v_all_arr[idx_arr])
                            else:
                                groups_v = None
            elif len(args) > 3 and data is None and x is None and y is None:
                if ds_values is not None:
                    ds_values = extract_1d_values(
                        data=data, key_or_values=raw_ds_values
                    )
                i = 0
                n_args = len(args)
                while i < n_args:
                    if i + 2 < n_args and isinstance(args[i + 2], str):
                        gx_raw, gy_raw = args[i], args[i + 1]
                        i += 3
                    elif i + 1 < n_args and isinstance(args[i + 1], str):
                        gy_raw = args[i]
                        gx_raw = None
                        i += 2
                    elif i + 1 < n_args:
                        gx_raw, gy_raw = args[i], args[i + 1]
                        i += 2
                    else:
                        gy_raw = args[i]
                        gx_raw = None
                        i += 1
                    gy_arr = np.asarray(gy_raw, dtype=np.float64)
                    if gy_arr.ndim == 2:
                        gx_base = (
                            np.arange(gy_arr.shape[0], dtype=np.float64)
                            if gx_raw is None
                            else np.asarray(gx_raw, dtype=np.float64).ravel()
                        )
                        for col_i in range(gy_arr.shape[1]):
                            groups_xy.append((gx_base, gy_arr[:, col_i].ravel()))
                    else:
                        gy_1d = gy_arr.ravel()
                        gx_1d = (
                            np.arange(gy_1d.shape[0], dtype=np.float64)
                            if gx_raw is None
                            else np.asarray(gx_raw, dtype=np.float64).ravel()
                        )
                        groups_xy.append((gx_1d, gy_1d))
            else:
                if ds_values is not None:
                    ds_values = extract_1d_values(
                        data=data, key_or_values=raw_ds_values
                    )
                rx, ry = x, y
                if len(args) == 1:
                    ry = args[0]
                elif len(args) == 2:
                    if (
                        isinstance(args[1], str)
                        and data is None
                        and rx is None
                        and ry is None
                    ):
                        ry = args[0]
                    else:
                        rx, ry = args[0], args[1]
                elif len(args) >= 3:
                    rx, ry = args[0], args[1]
                if data is not None:
                    rx, ry = extract_xy(data=data, x=rx, y=ry)
                if ry is None:
                    raise ValueError("plot(..., rasterize=True) requires y data")
                ry_probe = ry if isinstance(ry, np.ndarray) else np.asarray(ry)
                if ry_probe.ndim == 2:
                    ry_2d = np.asarray(ry_probe, dtype=np.float64)
                    gx_base = (
                        np.arange(ry_2d.shape[0], dtype=np.float64)
                        if rx is None
                        else np.asarray(rx, dtype=np.float64).ravel()
                    )
                    for col_i in range(ry_2d.shape[1]):
                        groups_xy.append((gx_base, ry_2d[:, col_i].ravel()))
                else:
                    if rx is None:
                        rx = np.arange(ry_probe.shape[0], dtype=np.float64)
                    groups_xy = [(rx, ry)]  # preserve zero-copy single-series ndarray

            if len(groups_xy) == 0:
                rx_final: Any = np.empty(0, dtype=np.float64)
                ry_final: Any = np.empty(0, dtype=np.float64)
                if ds_values is not None:
                    v_empty_chk = np.asarray(ds_values, dtype=np.float64).ravel()
                    if v_empty_chk.shape[0] != 0:
                        raise ValueError(
                            f"values length ({v_empty_chk.shape[0]}) does not match data length (0)"
                        )
                    rv_final: Any = np.empty(0, dtype=np.float64)
                else:
                    rv_final = None
            elif len(groups_xy) == 1:
                rx_final, ry_final = groups_xy[0]
                rv_final = groups_v[0] if groups_v is not None else ds_values
            else:
                sep = np.array([np.nan], dtype=np.float64)
                xs_parts: list[np.ndarray] = []
                ys_parts: list[np.ndarray] = []
                group_lens: list[int] = []
                for idx_g, (gx_g, gy_g) in enumerate(groups_xy):
                    if idx_g > 0:
                        xs_parts.append(sep)
                        ys_parts.append(sep)
                    gx_1 = np.asarray(gx_g, dtype=np.float64).ravel()
                    gy_1 = np.asarray(gy_g, dtype=np.float64).ravel()
                    xs_parts.append(gx_1)
                    ys_parts.append(gy_1)
                    group_lens.append(gx_1.shape[0])
                rx_final = np.concatenate(xs_parts)
                ry_final = np.concatenate(ys_parts)
                if ds_values is None:
                    rv_final = None
                elif groups_v is not None and len(groups_v) == len(groups_xy):
                    vs_parts: list[np.ndarray] = []
                    for idx_g, gv_g in enumerate(groups_v):
                        if idx_g > 0:
                            vs_parts.append(sep)
                        vs_parts.append(np.asarray(gv_g, dtype=np.float64).ravel())
                    rv_final = np.concatenate(vs_parts)
                else:
                    v_flat = np.asarray(ds_values, dtype=np.float64).ravel()
                    if v_flat.shape[0] == sum(group_lens):
                        vs_parts = []
                        off = 0
                        for idx_g, gl in enumerate(group_lens):
                            if idx_g > 0:
                                vs_parts.append(sep)
                            vs_parts.append(v_flat[off : off + gl])
                            off += gl
                        rv_final = np.concatenate(vs_parts)
                    else:
                        rv_final = v_flat

            eff_lbl = (
                str(labels)
                if labels is not None
                else (str(label) if label is not None else None)
            )
            return self.datashade(
                rx_final,
                ry_final,
                values=rv_final,
                kind="lines",
                agg=ds_agg,
                how=ds_how,
                cmap=ds_cmap,
                nx=ds_nx,
                ny=ds_ny,
                bins=ds_bins,
                resolution=ds_res,
                xlim=ds_xlim,
                ylim=ds_ylim,
                vmin=ds_vmin,
                vmax=ds_vmax,
                norm=ds_norm,
                spread=ds_spread,
                dynspread=ds_dynspread,
                alpha=float(alpha),
                min_alpha=float(ds_min_alpha),
                colorbar=colorbar,
                colorbar_kw=colorbar_kw,
                legend=legend,
                legend_kw=legend_kw,
                zorder=zorder,
                label=eff_lbl,
            )
        autoformat = (
            bool(rc.get("autoformat", True)) if autoformat is None else bool(autoformat)
        )
        eff_label = labels if labels is not None else label
        eff_means = bool(means or mean)
        eff_medians = bool(medians or median)

        # Barycentric (t, l, r) -> Cartesian (x, y) on ternary axes
        if (
            self._is_ternary
            and data is None
            and x is None
            and y is None
            and len(args) >= 3
        ):
            if len(args) == 3 and not isinstance(args[2], str):
                tx, ty = self._project_ternary(args[0], args[1], args[2])
                args = (tx, ty)
            elif len(args) == 4 and isinstance(args[3], str):
                tx, ty = self._project_ternary(args[0], args[1], args[2])
                args = (tx, ty, args[3])

        # Support multi-group positional args: plot(x1, y1, fmt1, x2, y2, fmt2, ...)
        if len(args) > 3 and data is None and x is None and y is None:
            multi_handles: list[_ArtistHandle] = []
            i = 0
            n_args = len(args)
            while i < n_args:
                if i + 2 < n_args and isinstance(args[i + 2], str):
                    grp_args = args[i : i + 3]
                    i += 3
                elif i + 1 < n_args and isinstance(args[i + 1], str):
                    grp_args = args[i : i + 2]
                    i += 2
                elif i + 1 < n_args:
                    grp_args = args[i : i + 2]
                    i += 2
                else:
                    grp_args = args[i : i + 1]
                    i += 1
                sub_res = self.plot(
                    *grp_args,
                    label=eff_label,
                    color=color,
                    c=c,
                    linewidth=linewidth,
                    lw=lw,
                    linestyle=linestyle,
                    ls=ls,
                    dashes=dashes,
                    solid_capstyle=solid_capstyle,
                    dash_capstyle=dash_capstyle,
                    marker=marker,
                    markersize=markersize,
                    ms=ms,
                    mec=mec,
                    markeredgecolor=markeredgecolor,
                    mfc=mfc,
                    markerfacecolor=markerfacecolor,
                    mew=mew,
                    markeredgewidth=markeredgewidth,
                    alpha=alpha,
                    step=step,
                    drawstyle=drawstyle,
                    transform=transform,
                    zorder=zorder,
                    negpos=negpos,
                    negcolor=negcolor,
                    poscolor=poscolor,
                    autoformat=autoformat,
                    means=eff_means,
                    medians=eff_medians,
                    barstds=barstds,
                    boxstds=boxstds,
                    shadestds=shadestds,
                    fadestds=fadestds,
                    barpctiles=barpctiles,
                    boxpctiles=boxpctiles,
                    shadepctiles=shadepctiles,
                    fadepctiles=fadepctiles,
                    cycle=cycle,
                    cycle_kw=cycle_kw,
                )
                multi_handles.extend(sub_res)
            self._maybe_add_guides(
                None,
                colorbar=colorbar,
                colorbar_kw=colorbar_kw,
                legend=legend,
                legend_kw=legend_kw,
            )
            return _ArtistList(self, multi_handles)

        fmt = None
        if len(args) == 1:
            if (
                data is None
                and (
                    x is not None or y is not None or hue is not None or by is not None
                )
                and (
                    _is_duck_xarray_dataarray(args[0])
                    or hasattr(args[0], "data_vars")
                    or (
                        hasattr(args[0], "columns")
                        and (hasattr(args[0], "iloc") or hasattr(args[0], "get_column"))
                    )
                )
            ):
                data = args[0]
            elif _is_skycoord(args[0]):
                x = args[0]
            else:
                y = args[0]
        elif len(args) == 2:
            if isinstance(args[1], str) and data is None and x is None and y is None:
                if _is_skycoord(args[0]):
                    x, fmt = args[0], args[1]
                else:
                    y, fmt = args[0], args[1]
            else:
                x, y = args[0], args[1]
        elif len(args) == 3:
            x, y, fmt = args[0], args[1], args[2]
        elif len(args) > 3:
            raise TypeError(
                f"plot() expected at most 3 positional arguments, got {len(args)}"
            )

        auto_xlabel: str | None = None
        auto_ylabel: str | None = None
        if data is None and x is None and _is_duck_xarray_dataarray(y):
            da = y
            dims = tuple(getattr(da, "dims", ()))
            coords = getattr(da, "coords", {})
            if dims:
                dim0 = dims[0]
                if dim0 in coords:
                    coord0 = coords[dim0]
                    x = getattr(coord0, "values", coord0)
                    if autoformat:
                        auto_xlabel = _format_xarray_label(coord0, fallback=str(dim0))
                elif autoformat:
                    auto_xlabel = str(dim0)
            if autoformat:
                auto_ylabel = _format_xarray_label(da)
            y = da.values
        else:
            if data is None and _is_duck_xarray_dataarray(x):
                if autoformat:
                    auto_xlabel = _format_xarray_label(x)
                x = x.values
            if data is None and _is_duck_xarray_dataarray(y):
                if autoformat:
                    auto_ylabel = _format_xarray_label(y)
                y = y.values
            elif (
                data is None
                and x is None
                and y is not None
                and hasattr(y, "index")
                and hasattr(y, "columns")
            ):
                idx_obj = getattr(y, "index", None)
                if idx_obj is not None:
                    if autoformat and getattr(idx_obj, "name", None):
                        auto_xlabel = str(idx_obj.name)
                    x = idx_obj
            elif (
                data is None
                and x is None
                and y is not None
                and hasattr(y, "index")
                and hasattr(y, "name")
                and not hasattr(y, "columns")
            ):
                # pandas Series: extract index as x, Series.name as ylabel and default label
                idx_obj = getattr(y, "index", None)
                if idx_obj is not None:
                    if autoformat and getattr(idx_obj, "name", None):
                        auto_xlabel = str(idx_obj.name)
                    x = idx_obj
                s_name = getattr(y, "name", None)
                if s_name is not None:
                    if (
                        autoformat
                        and auto_ylabel is None
                        and not self._format_meta.get("ylabel")
                    ):
                        auto_ylabel = str(s_name)
                    if eff_label is None:
                        eff_label = str(s_name)

        if _is_duck_pint_quantity(x):
            x, pint_x = self._convert_pint_axis(x, "x", autoformat)
            if pint_x is not None:
                if auto_xlabel is None:
                    auto_xlabel = pint_x
                elif "[" not in auto_xlabel:
                    auto_xlabel = f"{auto_xlabel} {pint_x}"
        if _is_duck_pint_quantity(y):
            y, pint_y = self._convert_pint_axis(y, "y", autoformat)
            if pint_y is not None:
                if auto_ylabel is None:
                    auto_ylabel = pint_y
                elif "[" not in auto_ylabel:
                    auto_ylabel = f"{auto_ylabel} {pint_y}"

        # Preserve raw temporal X (cftime / datetime64 / datetime) before numeric conversion.
        # Only cftime arrays use day-offsets; stdlib datetime/date/datetime64/Timestamp
        # flow directly to to_numeric_or_categorical() -> Unix seconds (ScaleKind::DateTime).
        raw_x_temporal: Any = None
        if x is not None and not isinstance(x, str):
            raw_x_temporal = x
            x_probe = np.asarray(x)
            if _mp_data.is_cftime_array(x_probe):
                t0 = x_probe.flat[0]
                try:
                    x = np.asarray(
                        [
                            (t - t0).days + (t - t0).seconds / 86400.0
                            for t in x_probe.ravel()
                        ],
                        dtype=np.float64,
                    )
                except Exception:
                    x = np.arange(x_probe.size, dtype=np.float64)

        if autoformat:
            self._apply_autoformat_labels(auto_xlabel, auto_ylabel)

        fmt_col, fmt_mk, fmt_ls = _parse_mpl_fmt(fmt) if fmt else (None, None, None)
        resolved_color = _coerce_single_color(
            color if color is not None else (c if c is not None else fmt_col)
        )
        _n_cyc_hint = 1
        if data is None and hue is None and by is None and y is not None:
            _y_pr = np.asarray(y)
            if _y_pr.ndim == 2 and not (bool(eff_means or eff_medians)):
                _n_cyc_hint = int(_y_pr.shape[1])
        cycle_info = self._resolve_call_cycle_entries(
            cycle, cycle_kw, n_items=_n_cyc_hint
        )
        call_entries: list[dict[str, Any]] | None = (
            cycle_info[0] if cycle_info is not None else None
        )
        call_offset: int = cycle_info[1] if cycle_info is not None else 0
        call_colors: list[str] | None = (
            [str(e["color"]) for e in call_entries if "color" in e]
            if call_entries is not None
            else None
        ) or None
        resolved_lw = (
            linewidth
            if linewidth is not None
            else (
                lw
                if lw is not None
                else (float(rc["linewidth"]) if rc.is_explicit("linewidth") else None)
            )
        )
        resolved_ls = (
            linestyle if linestyle is not None else (ls if ls is not None else fmt_ls)
        )
        resolved_ls_str, resolved_dash_pattern, resolved_dash_offset = (
            _normalize_linestyle_and_dashes(resolved_ls, dashes=dashes)
        )
        resolved_capstyle: str | None = None
        if resolved_dash_pattern is not None or (
            resolved_ls_str is not None
            and resolved_ls_str not in ("-", "solid", "none", "None", "")
        ):
            resolved_capstyle = (
                str(dash_capstyle)
                if dash_capstyle is not None
                else (str(solid_capstyle) if solid_capstyle is not None else None)
            )
        elif solid_capstyle is not None:
            resolved_capstyle = str(solid_capstyle)
        elif dash_capstyle is not None:
            resolved_capstyle = str(dash_capstyle)
        resolved_mk = marker if marker is not None else fmt_mk
        resolved_ms = markersize if markersize is not None else ms
        resolved_mfc = _coerce_single_color(
            markerfacecolor if markerfacecolor is not None else mfc
        )
        resolved_mec = _coerce_single_color(
            markeredgecolor if markeredgecolor is not None else mec
        )
        resolved_mew = (
            float(markeredgewidth)
            if markeredgewidth is not None
            else (float(mew) if mew is not None else None)
        )
        resolved_step = step if step is not None else drawstyle
        created_handles: list[_ArtistHandle] = []

        def _cycle_prop(idx_i: int, key: str, explicit_val: Any) -> Any:
            if explicit_val is not None:
                return explicit_val
            if call_entries is None:
                return None
            ent = call_entries[(call_offset + idx_i) % len(call_entries)]
            return ent.get(key)

        if _is_wcs_transform(transform) or _is_skycoord(x):
            tx = transform if transform is not None else (self._wcs_frame or "world")
            gx_pix, gy_pix = transform_xy_for_wcs(self, x, y, tx)
            use_col = (
                resolved_color
                if resolved_color is not None
                else (
                    call_colors[0]
                    if call_colors
                    else self._handle.next_cycle_color(self._id)
                )
            )
            lbl_str = (
                eff_label
                if isinstance(eff_label, str) or eff_label is None
                else str(eff_label)
            )
            s_idx = self._handle.add_line(
                self._id,
                gx_pix,
                gy_pix,
                label=lbl_str,
                color=use_col,
                linewidth=resolved_lw,
                linestyle=resolved_ls_str,
                marker=resolved_mk,
                markersize=resolved_ms,
                markerfacecolor=resolved_mfc,
                markeredgecolor=resolved_mec,
                markeredgewidth=resolved_mew,
                dash_pattern=resolved_dash_pattern,
                dash_offset=resolved_dash_offset,
                capstyle=resolved_capstyle,
                alpha=float(alpha),
                step=resolved_step,
                zorder=zorder,
            )
            created_handles.append(
                _ArtistHandle(
                    self,
                    kind="line",
                    label=lbl_str,
                    color=use_col,
                    linewidth=resolved_lw,
                    linestyle=resolved_ls_str,
                    marker=resolved_mk,
                    markersize=resolved_ms,
                    markerfacecolor=resolved_mfc,
                    markeredgecolor=resolved_mec,
                    markeredgewidth=resolved_mew,
                    drawstyle=resolved_step,
                    alpha=float(alpha),
                    series_idx=s_idx,
                )
            )
            self.lines.extend(created_handles)
            self._maybe_add_guides(
                None,
                colorbar=colorbar,
                colorbar_kw=colorbar_kw,
                legend=legend,
                legend_kw=legend_kw,
            )
            return _ArtistList(self, created_handles)

        has_stat_reduction = bool(eff_means or eff_medians) or any(
            v is not None and v is not False
            for v in (
                barstds,
                boxstds,
                shadestds,
                fadestds,
                barpctiles,
                boxpctiles,
                shadepctiles,
                fadepctiles,
            )
        )

        # Handle 2D y input directly (no data/hue)
        if data is None and hue is None and by is None and y is not None:
            try:
                y_arr = _to_float_array(y)
            except (TypeError, ValueError):
                y_arr = None
            if y_arr is not None and y_arr.ndim == 2:
                y_2d = y_arr
                x_2d: np.ndarray | None = None
                if x is None:
                    x_num = np.arange(y_2d.shape[0], dtype=np.float64)
                    x_cats, x_dt = None, False
                else:
                    x_probe = np.asarray(x)
                    if x_probe.ndim == 2:
                        x_2d = _to_float_array(x)
                        x_num = x_2d[:, 0]
                        x_cats, x_dt = None, False
                    else:
                        x_num, x_cats, x_dt = to_numeric_or_categorical(x)
                        if autoformat and x_cats is None and not x_dt:
                            self._maybe_auto_reverse(x_arr=x_num)
                self._apply_auto_axis_types(x_cats, None, x_dt, False)
                if raw_x_temporal is not None and x_2d is None:
                    self._apply_temporal_x_ticks(raw_x_temporal, x_num, x_dt)

                if has_stat_reduction:
                    use_col = (
                        resolved_color
                        if resolved_color is not None
                        else (
                            call_colors[0]
                            if call_colors
                            else self._handle.next_cycle_color(self._id)
                        )
                    )
                    center = self._draw_2d_stat_reduction(
                        x_num,
                        y_2d,
                        means=eff_means,
                        medians=eff_medians,
                        barstds=barstds,
                        boxstds=boxstds,
                        shadestds=shadestds,
                        fadestds=fadestds,
                        barpctiles=barpctiles,
                        boxpctiles=boxpctiles,
                        shadepctiles=shadepctiles,
                        fadepctiles=fadepctiles,
                        color=use_col,
                        alpha=float(alpha),
                        zorder=zorder,
                    )
                    lbl_str = (
                        eff_label
                        if isinstance(eff_label, str) or eff_label is None
                        else str(eff_label)
                    )
                    s_idx = self._handle.add_line(
                        self._id,
                        x_num,
                        center,
                        label=lbl_str,
                        color=use_col,
                        linewidth=resolved_lw,
                        linestyle=resolved_ls_str,
                        marker=resolved_mk,
                        markersize=resolved_ms,
                        markerfacecolor=resolved_mfc,
                        markeredgecolor=resolved_mec,
                        markeredgewidth=resolved_mew,
                        dash_pattern=resolved_dash_pattern,
                        dash_offset=resolved_dash_offset,
                        capstyle=resolved_capstyle,
                        alpha=float(alpha),
                        step=resolved_step,
                        zorder=zorder,
                    )
                    created_handles.append(
                        _ArtistHandle(
                            self,
                            kind="line",
                            label=lbl_str,
                            color=use_col,
                            linewidth=resolved_lw,
                            linestyle=resolved_ls_str,
                            marker=resolved_mk,
                            markersize=resolved_ms,
                            markerfacecolor=resolved_mfc,
                            markeredgecolor=resolved_mec,
                            markeredgewidth=resolved_mew,
                            drawstyle=resolved_step,
                            alpha=float(alpha),
                            series_idx=s_idx,
                        )
                    )
                else:
                    # Iterate columns of 2D y (and 2D x if provided)
                    if x_2d is not None:
                        mat = y_2d if y_2d.shape[0] == x_2d.shape[0] else y_2d.T
                        ncols = min(x_2d.shape[1], mat.shape[1])
                    else:
                        mat = (
                            y_2d
                            if y_2d.shape[0] == x_num.size
                            else (y_2d.T if y_2d.shape[1] == x_num.size else y_2d)
                        )
                        ncols = mat.shape[1]
                    if isinstance(eff_label, (list, tuple)):
                        lbls = list(eff_label)
                    elif eff_label is None and hasattr(y, "columns"):
                        lbls = [str(col_n) for col_n in y.columns]
                    else:
                        lbls = [eff_label if i == 0 else None for i in range(ncols)]
                    for col_idx in range(ncols):
                        col_color = _cycle_prop(col_idx, "color", resolved_color)
                        col_ls_raw = _cycle_prop(col_idx, "linestyle", resolved_ls)
                        col_ls, col_dp, col_do = _normalize_linestyle_and_dashes(
                            col_ls_raw, dashes=dashes
                        )
                        col_lw = _cycle_prop(col_idx, "linewidth", resolved_lw)
                        col_mk = _cycle_prop(col_idx, "marker", resolved_mk)
                        col_ms = _cycle_prop(col_idx, "markersize", resolved_ms)
                        col_alpha = float(_cycle_prop(col_idx, "alpha", None) or alpha)
                        col_lbl = lbls[col_idx] if col_idx < len(lbls) else None
                        col_lbl_str = str(col_lbl) if col_lbl is not None else None
                        col_x = x_2d[:, col_idx] if x_2d is not None else x_num
                        s_idx = self._current_series_count()
                        self._emit_line_or_negpos(
                            col_x,
                            mat[:, col_idx],
                            label=col_lbl_str,
                            color=col_color,
                            linewidth=col_lw,
                            linestyle=col_ls,
                            marker=col_mk,
                            markersize=col_ms,
                            markerfacecolor=resolved_mfc,
                            markeredgecolor=resolved_mec,
                            markeredgewidth=resolved_mew,
                            dash_pattern=col_dp,
                            dash_offset=col_do,
                            capstyle=resolved_capstyle,
                            alpha=col_alpha,
                            step=resolved_step,
                            zorder=zorder,
                            negpos=bool(negpos),
                            negcolor=negcolor,
                            poscolor=poscolor,
                        )
                        created_handles.append(
                            _ArtistHandle(
                                self,
                                kind="line",
                                label=col_lbl_str,
                                color=col_color,
                                linewidth=col_lw,
                                linestyle=col_ls,
                                marker=col_mk,
                                markersize=col_ms,
                                markerfacecolor=resolved_mfc,
                                markeredgecolor=resolved_mec,
                                markeredgewidth=resolved_mew,
                                drawstyle=resolved_step,
                                alpha=col_alpha,
                                series_idx=s_idx,
                            )
                        )
                self.lines.extend(created_handles)
                self._maybe_add_guides(
                    None,
                    colorbar=colorbar,
                    colorbar_kw=colorbar_kw,
                    legend=legend,
                    legend_kw=legend_kw,
                )
                return _ArtistList(self, created_handles)

        _x_explicit = x is not None
        _auto_rev_axis = extra_kwargs.get("_auto_reverse_axis", "x")
        groups = extract_grouped_hue(data=data, x=x, y=y, hue=hue, by=by)
        for idx, (hue_label, grp) in enumerate(groups):
            gx = grp["x"]
            gy = grp["y"]
            if gy is None:
                raise ValueError("plot() requires y data")
            if isinstance(gy, np.ma.MaskedArray):
                gy = np.ma.filled(gy, np.nan)
            if isinstance(gx, np.ma.MaskedArray):
                gx = np.ma.filled(gx, np.nan)
            if gx is None:
                gx = np.arange(len(gy), dtype=np.float64)
            x_num, x_cats, x_dt = to_numeric_or_categorical(gx)
            y_num, y_cats, y_dt = to_numeric_or_categorical(gy)
            self._apply_auto_axis_types(x_cats, y_cats, x_dt, y_dt)
            if raw_x_temporal is not None:
                self._apply_temporal_x_ticks(raw_x_temporal, x_num, x_dt)
            elif gx is not None:
                self._apply_temporal_x_ticks(gx, x_num, x_dt)
            if (
                autoformat
                and _auto_rev_axis == "x"
                and _x_explicit
                and x_cats is None
                and not x_dt
            ):
                self._maybe_auto_reverse(x_arr=x_num)
            elif autoformat and _auto_rev_axis == "y" and y_cats is None and not y_dt:
                self._maybe_auto_reverse(y_arr=y_num)

            grp_label = (
                str(hue_label)
                if hue_label is not None
                else (
                    eff_label
                    if isinstance(eff_label, str) or eff_label is None
                    else str(eff_label)
                )
            )
            grp_color = _cycle_prop(idx, "color", resolved_color)
            grp_ls_raw = _cycle_prop(idx, "linestyle", resolved_ls)
            grp_ls, grp_dp, grp_do = _normalize_linestyle_and_dashes(
                grp_ls_raw, dashes=dashes
            )
            grp_lw = _cycle_prop(idx, "linewidth", resolved_lw)
            grp_mk = _cycle_prop(idx, "marker", resolved_mk)
            grp_ms = _cycle_prop(idx, "markersize", resolved_ms)
            grp_alpha = float(_cycle_prop(idx, "alpha", None) or alpha)
            s_idx = self._current_series_count()
            self._emit_line_or_negpos(
                x_num,
                y_num,
                label=grp_label,
                color=grp_color,
                linewidth=grp_lw,
                linestyle=grp_ls,
                marker=grp_mk,
                markersize=grp_ms,
                markerfacecolor=resolved_mfc,
                markeredgecolor=resolved_mec,
                markeredgewidth=resolved_mew,
                dash_pattern=grp_dp,
                dash_offset=grp_do,
                capstyle=resolved_capstyle,
                alpha=grp_alpha,
                step=resolved_step,
                zorder=zorder,
                negpos=bool(negpos),
                negcolor=negcolor,
                poscolor=poscolor,
            )
            created_handles.append(
                _ArtistHandle(
                    self,
                    kind="line",
                    label=grp_label,
                    color=grp_color,
                    linewidth=grp_lw,
                    linestyle=grp_ls,
                    marker=grp_mk,
                    markersize=grp_ms,
                    markerfacecolor=resolved_mfc,
                    markeredgecolor=resolved_mec,
                    markeredgewidth=resolved_mew,
                    drawstyle=resolved_step,
                    alpha=grp_alpha,
                    series_idx=s_idx,
                )
            )
        self.lines.extend(created_handles)
        self._maybe_add_guides(
            None,
            colorbar=colorbar,
            colorbar_kw=colorbar_kw,
            legend=legend,
            legend_kw=legend_kw,
        )
        return _ArtistList(self, created_handles)

    line = plot

    def linex(self, y: Any, x: Any = None, **kwargs: Any) -> Axes:
        """Plot lines with swapped positional order `(y, x)` (or `(y,)` with `x = arange(len(y))`)."""
        if x is None:
            y_arr = np.asarray(y)
            x_arr = np.arange(len(y_arr), dtype=np.float64)
            return self.plot(x_arr, y, _auto_reverse_axis="y", **kwargs)
        return self.plot(x, y, _auto_reverse_axis="y", **kwargs)

    plotx = linex

    def semilogx(self, *args: Any, base: float = 10.0, **kwargs: Any) -> Axes:
        """Plot lines with a logarithmic X axis."""
        self.plot(*args, **kwargs)
        self.set_xscale("log", base=float(base))
        return self

    def semilogy(self, *args: Any, base: float = 10.0, **kwargs: Any) -> Axes:
        """Plot lines with a logarithmic Y axis."""
        self.plot(*args, **kwargs)
        self.set_yscale("log", base=float(base))
        return self

    def loglog(
        self,
        *args: Any,
        basex: float | None = None,
        basey: float | None = None,
        base: float = 10.0,
        **kwargs: Any,
    ) -> Axes:
        """Plot lines with logarithmic X and Y axes."""
        self.plot(*args, **kwargs)
        self.set_xscale("log", base=float(basex if basex is not None else base))
        self.set_yscale("log", base=float(basey if basey is not None else base))
        return self

    def scatter(
        self,
        *args: Any,
        x: Any = None,
        y: Any = None,
        s: Any = None,
        c: Any = None,
        data: Any = None,
        hue: Any = None,
        by: Any = None,
        color: Any = None,
        fc: Any = None,
        facecolor: Any = None,
        facecolors: Any = None,
        cmap: Any = None,
        colormap: Any = None,
        cmap_kw: dict[str, Any] | None = None,
        vmin: float | None = None,
        vmax: float | None = None,
        vcenter: float | None = None,
        norm: Any = None,
        norm_kw: dict[str, Any] | None = None,
        levels: Any = None,
        values: Any = None,
        discrete: bool | None = None,
        robust: bool | float | tuple[float, float] | None = None,
        symmetric: bool = False,
        positive: bool = False,
        negative: bool = False,
        nozero: bool = False,
        extend: str | None = None,
        marker: str | None = None,
        ec: Any = None,
        edgecolor: Any = None,
        edgecolors: Any = None,
        edgewidth: float | None = None,
        linewidths: float | None = None,
        linewidth: float | None = None,
        lw: float | None = None,
        size: Any = None,
        sizes: Any = None,
        ms: Any = None,
        markersize: Any = None,
        area_size: bool | None = None,
        absolute_size: bool | None = None,
        smin: float | None = None,
        smax: float | None = None,
        inbounds: bool | None = None,
        alpha: Any = 1.0,
        label: Any = None,
        labels: Any = None,
        transform: Any = None,
        zorder: int | None = None,
        means: bool = False,
        medians: bool = False,
        mean: bool = False,
        median: bool = False,
        barstds: Any = None,
        boxstds: Any = None,
        shadestds: Any = None,
        fadestds: Any = None,
        barstd: Any = None,
        boxstd: Any = None,
        shadestd: Any = None,
        fadestd: Any = None,
        barpctiles: Any = None,
        boxpctiles: Any = None,
        shadepctiles: Any = None,
        fadepctiles: Any = None,
        barpctile: Any = None,
        boxpctile: Any = None,
        shadepctile: Any = None,
        fadepctile: Any = None,
        cycle: Any = None,
        cycle_kw: dict[str, Any] | None = None,
        colorbar: Any = None,
        colorbar_kw: dict[str, Any] | None = None,
        legend: Any = None,
        legend_kw: dict[str, Any] | None = None,
        rasterize: bool = False,
        **extra_kwargs: Any,
    ) -> Mappable | _ArtistHandle:
        """Draw a 2D (or ternary barycentric) scatter plot with optional color and size mapping.

        Parameters
        ----------
        *args : array-like
            ``(x, y)``, ``(x, y, s)``, or ``(x, y, s, c)`` positional coordinates.
        s : float or array-like, optional
            Marker area(s) in ``pt**2``.
        c, cmap, vmin, vmax : Any, optional
            Color spec or numeric array mapped through ``cmap`` (returns a ``Mappable``).
        data, hue, by : Any, optional
            Optional DataFrame/mapping container and grouping variable.
        zorder : int or float, optional
            Drawing layer order (rounded to the nearest integer layer).
        rasterize : bool, default False
            When ``True``, delegate to :meth:`datashade` with ``kind="points"`` for
            high-speed pure-Rust raster aggregation of millions of points.

        Returns
        -------
        Mappable or _ArtistHandle
            ``Mappable`` when ``c`` is numeric or ``rasterize=True`` (for ``colorbar``),
            otherwise an artist handle.

        Example
        -------
        >>> fig, ax = plt.subplots()
        >>> m = ax.scatter(x, y, c=z, s=36, cmap="viridis")
        """
        if zorder is not None and not isinstance(zorder, bool):
            zorder = round(float(zorder))
        if inbounds:
            self._handle.format_axes(self._id, inbounds=True)
        if rasterize:
            rx, ry, rc_val = x, y, c
            if len(args) >= 1 and rx is None:
                rx = args[0]
            if len(args) >= 2 and ry is None:
                ry = args[1]
            if len(args) >= 4 and rc_val is None:
                rc_val = args[3]
            ds_values: Any = values
            if data is not None:
                rx, ry = extract_xy(data=data, x=rx, y=ry)
                if isinstance(rc_val, str) and rc_val in data:
                    rc_val = data[rc_val]
                if isinstance(ds_values, str) and ds_values in data:
                    ds_values = data[ds_values]
            if ry is None and rx is not None:
                ry = rx
                rx = np.arange(np.asarray(ry).shape[0], dtype=np.float64)
            if rx is None or ry is None:
                raise ValueError("scatter(..., rasterize=True) requires x and y data")

            n_pts = (
                rx.shape[0]
                if (isinstance(rx, np.ndarray) and rx.ndim == 1)
                else np.asarray(rx).ravel().shape[0]
            )
            ds_categories = extra_kwargs.pop("categories", None)
            ds_color_key = extra_kwargs.pop("color_key", None)

            from_color_kw = rc_val is None and color is not None
            color_source = rc_val if rc_val is not None else color

            if color_source is not None and ds_values is None and ds_categories is None:
                if isinstance(color_source, str):
                    parse_color_rgba(color_source)
                    ds_categories = np.zeros(n_pts, dtype=np.uint32)
                    ds_color_key = [color_source]
                else:
                    cs_arr = np.asarray(color_source)
                    is_single_rgba = (
                        cs_arr.ndim == 1
                        and cs_arr.shape[0] in (3, 4)
                        and cs_arr.dtype.kind in ("f", "i", "u")
                        and (
                            from_color_kw
                            or (
                                isinstance(color_source, tuple)
                                and n_pts != cs_arr.shape[0]
                            )
                        )
                    )
                    if is_single_rgba:
                        rgba_t = tuple(float(v) for v in cs_arr.tolist())
                        parse_color_rgba(rgba_t)
                        ds_categories = np.zeros(n_pts, dtype=np.uint32)
                        ds_color_key = [rgba_t]
                    elif (
                        cs_arr.ndim == 2
                        and cs_arr.shape[0] == n_pts
                        and cs_arr.shape[1] in (3, 4)
                        and cs_arr.dtype.kind in ("f", "i", "u")
                    ):
                        uniq_rgb: list[tuple[float, ...]] = []
                        seen_rgb: dict[tuple[float, ...], int] = {}
                        codes_rgb = np.empty(n_pts, dtype=np.uint32)
                        for idx_c, row in enumerate(cs_arr.tolist()):
                            key_t = tuple(float(v) for v in row)
                            parse_color_rgba(key_t)
                            ci = seen_rgb.get(key_t)
                            if ci is None:
                                ci = len(uniq_rgb)
                                seen_rgb[key_t] = ci
                                uniq_rgb.append(key_t)
                            codes_rgb[idx_c] = ci
                        ds_categories = codes_rgb
                        ds_color_key = uniq_rgb
                    elif cs_arr.ndim == 1:
                        if cs_arr.shape[0] != n_pts:
                            raise ValueError(
                                f"scatter(..., rasterize=True) color/c length ({cs_arr.shape[0]}) != x length ({n_pts})"
                            )
                        if cs_arr.dtype.kind in ("f", "i", "u") and not from_color_kw:
                            ds_values = cs_arr
                        else:
                            uniq_order: list[Any] = []
                            seen_map: dict[Any, int] = {}
                            codes_arr = np.empty(n_pts, dtype=np.uint32)
                            for idx_c, item in enumerate(cs_arr.tolist()):
                                ci = seen_map.get(item)
                                if ci is None:
                                    ci = len(uniq_order)
                                    seen_map[item] = ci
                                    uniq_order.append(item)
                                codes_arr[idx_c] = ci
                            all_colors = True
                            for item in uniq_order:
                                try:
                                    parse_color_rgba(item)
                                except (ValueError, TypeError):
                                    all_colors = False
                                    break
                            ds_categories = codes_arr
                            if all_colors:
                                ds_color_key = uniq_order
                    else:
                        raise ValueError(
                            f"scatter(..., rasterize=True) expected 1D c/color array or (N, 3|4) RGB(A) array matching x length ({n_pts}), got shape {cs_arr.shape}"
                        )

            ds_agg = extra_kwargs.pop(
                "agg", "mean" if ds_values is not None else "count"
            )
            ds_how = extra_kwargs.pop("how", None)
            ds_cmap = (
                cmap
                if cmap is not None
                else (colormap if colormap is not None else "viridis")
            )
            ds_nx = extra_kwargs.pop("nx", None)
            ds_ny = extra_kwargs.pop("ny", None)
            ds_bins = extra_kwargs.pop("bins", None)
            ds_res = extra_kwargs.pop("resolution", None)
            ds_xlim = extra_kwargs.pop("xlim", None)
            ds_ylim = extra_kwargs.pop("ylim", None)
            ds_spread = extra_kwargs.pop("spread", 0)
            ds_dynspread = extra_kwargs.pop("dynspread", False)
            ds_min_alpha = extra_kwargs.pop("min_alpha", 0.15)
            if extra_kwargs:
                unknown = ", ".join(sorted(extra_kwargs))
                raise TypeError(
                    f"scatter(..., rasterize=True) got unexpected keyword argument(s): {unknown}"
                )
            eff_alpha = (
                float(alpha) if isinstance(alpha, (int, float, np.number)) else 1.0
            )
            eff_lbl = (
                str(labels)
                if labels is not None
                else (str(label) if label is not None else None)
            )
            return self.datashade(
                rx,
                ry,
                values=ds_values,
                categories=ds_categories,
                color_key=ds_color_key,
                kind="points",
                agg=ds_agg,
                how=ds_how,
                cmap=ds_cmap,
                nx=ds_nx,
                ny=ds_ny,
                bins=ds_bins,
                resolution=ds_res,
                xlim=ds_xlim,
                ylim=ds_ylim,
                vmin=vmin,
                vmax=vmax,
                norm=norm,
                spread=ds_spread,
                dynspread=ds_dynspread,
                alpha=eff_alpha,
                min_alpha=float(ds_min_alpha),
                colorbar=colorbar,
                colorbar_kw=colorbar_kw,
                legend=legend,
                legend_kw=legend_kw,
                zorder=zorder,
                label=eff_lbl,
            )
        if args:
            if (
                self._is_ternary
                and data is None
                and x is None
                and y is None
                and len(args) >= 3
            ):
                x, y = self._project_ternary(args[0], args[1], args[2])
                if len(args) >= 4 and s is None:
                    s = args[3]
                if len(args) >= 5 and c is None:
                    c = args[4]
                if len(args) > 5:
                    raise TypeError(
                        f"scatter() on ternary axes takes at most 5 positional args (t, l, r, s, c), got {len(args)}"
                    )
            else:
                if len(args) >= 1:
                    if x is not None:
                        raise TypeError(
                            "scatter() got multiple values for argument 'x'"
                        )
                    x = args[0]
                if len(args) >= 2:
                    if y is not None:
                        raise TypeError(
                            "scatter() got multiple values for argument 'y'"
                        )
                    y = args[1]
                if len(args) >= 3:
                    if s is not None:
                        raise TypeError(
                            "scatter() got multiple values for argument 's'"
                        )
                    s = args[2]
                if len(args) >= 4:
                    if c is not None:
                        raise TypeError(
                            "scatter() got multiple values for argument 'c'"
                        )
                    c = args[3]
                if len(args) > 4:
                    raise TypeError(
                        f"scatter() takes at most 4 positional arguments (x, y, s, c), got {len(args)}"
                    )

        # Support 1-arg scatter(y)
        _auto_x_from_1arg = False
        if y is None and x is not None and data is None and not _is_skycoord(x):
            y = x
            y_probe = np.asarray(y)
            if y_probe.ndim >= 1:
                n_pts = y_probe.shape[0]
            else:
                n_pts = _mp_data._to_numpy_1d(y).size
            x = np.arange(n_pts, dtype=np.float64)
            _auto_x_from_1arg = True

        raw_cmap = cmap if cmap is not None else colormap
        eff_ec = (
            edgecolor
            if edgecolor is not None
            else (edgecolors if edgecolors is not None else ec)
        )
        eff_ec_coerced = _coerce_single_color(eff_ec)
        resolved_ec = (
            None
            if (eff_ec_coerced is None or str(eff_ec_coerced).strip().lower() == "none")
            else str(eff_ec_coerced)
        )
        resolved_ew = (
            edgewidth
            if edgewidth is not None
            else (
                linewidths
                if linewidths is not None
                else (linewidth if linewidth is not None else lw)
            )
        )
        eff_fc = (
            fc
            if fc is not None
            else (facecolor if facecolor is not None else facecolors)
        )
        eff_label = labels if labels is not None else label
        _sc_n_hint = 1
        if data is None and hue is None and by is None and y is not None:
            _sy_pr = np.asarray(y)
            if _sy_pr.ndim == 2:
                _sc_n_hint = int(_sy_pr.shape[1])
        sc_cycle_info = self._resolve_call_cycle_entries(
            cycle, cycle_kw, n_items=_sc_n_hint
        )
        sc_call_entries: list[dict[str, Any]] | None = (
            sc_cycle_info[0] if sc_cycle_info is not None else None
        )
        sc_call_offset: int = sc_cycle_info[1] if sc_cycle_info is not None else 0
        call_colors: list[str] | None = (
            [str(e["color"]) for e in sc_call_entries if "color" in e]
            if sc_call_entries is not None
            else None
        ) or None

        def _sc_cycle_prop(idx_i: int, *keys: str) -> Any:
            if sc_call_entries is None:
                return None
            ent = sc_call_entries[(sc_call_offset + idx_i) % len(sc_call_entries)]
            for k in keys:
                if k in ent and ent[k] is not None:
                    return ent[k]
            return None

        # Resolve size aliases with UltraPlot's area_size / absolute_size scaling
        eff_s = s
        for cand_s in (size, sizes, ms, markersize):
            if eff_s is None and cand_s is not None:
                eff_s = cand_s
        if data is not None and isinstance(eff_s, str):
            eff_s = extract_1d_values(data=data, key_or_values=eff_s)
        _default_ms = (
            float(rc["lines.markersize"]) if rc.is_explicit("lines.markersize") else 6.0
        )
        if eff_s is not None:
            s_arr_probe = _to_float_array(eff_s)
            eff_area = True if area_size is None else bool(area_size)
            finite_s = s_arr_probe[np.isfinite(s_arr_probe)]
            s_min_d = float(np.min(finite_s)) if finite_s.size > 0 else 0.0
            s_max_d = float(np.max(finite_s)) if finite_s.size > 0 else 0.0
            if absolute_size is not None:
                should_rescale = (
                    (not bool(absolute_size))
                    or (smin is not None)
                    or (smax is not None)
                )
            elif smin is not None or smax is not None:
                should_rescale = True
            elif not eff_area:
                should_rescale = False
            else:
                # When absolute_size is omitted, rescale normalized [0, 1] size arrays
                # (e.g. test_column_iteration) proportionally to markersize**2 while
                # preserving explicit pt^2 size arrays (e.g. [20, 40, 80]).
                should_rescale = (
                    (s_arr_probe.size > 1)
                    and (s_max_d <= 1.0 + 1e-12)
                    and (s_min_d >= 0.0)
                )
            if should_rescale and finite_s.size > 0 and s_max_d > s_min_d:
                lo_s = 1.0 if smin is None else float(smin)
                hi_s = (
                    (_default_ms**2 if eff_area else _default_ms)
                    if smax is None
                    else float(smax)
                )
                s_arr_probe = lo_s + (s_arr_probe - s_min_d) / (s_max_d - s_min_d) * (
                    hi_s - lo_s
                )
            if not eff_area:
                s_arr_probe = np.square(s_arr_probe)
            eff_s = s_arr_probe
        elif sc_call_entries is None or not any(
            k in sc_call_entries[0] for k in ("sizes", "s", "size", "markersize", "ms")
        ):
            eff_s = _default_ms**2

        # Coerce scalar/vector alpha safely
        if isinstance(alpha, (list, tuple, np.ndarray)):
            a_arr = np.asarray(alpha, dtype=np.float64).ravel()
            eff_alpha = float(np.nanmean(a_arr)) if a_arr.size > 0 else 1.0
        else:
            eff_alpha = float(alpha)

        # Resolve color / facecolor / c (supporting per-point string color lists)
        c_values = None
        per_point_str_colors: list[str] | None = None
        resolved_color: Any = _coerce_single_color(
            color if color is not None else eff_fc
        )
        if (
            isinstance(resolved_color, (list, tuple))
            and len(resolved_color) > 0
            and isinstance(resolved_color[0], str)
        ):
            if len(resolved_color) > 1:
                per_point_str_colors = [str(v) for v in resolved_color]
            resolved_color = str(resolved_color[0])
        elif (
            isinstance(resolved_color, str) and resolved_color.strip().lower() == "none"
        ):
            resolved_color = "#00000000"

        if c is not None:
            if data is not None and isinstance(c, str):
                c_values = extract_1d_values(data=data, key_or_values=c)
            elif isinstance(c, str):
                resolved_color = c
            else:
                c_probe = np.asarray(c)
                if c_probe.dtype.kind in ("U", "S", "O"):
                    if c_probe.size > 0 and isinstance(c_probe.flat[0], str):
                        if c_probe.size > 1:
                            per_point_str_colors = [str(v) for v in c_probe.ravel()]
                        resolved_color = str(c_probe.flat[0])
                else:
                    c_values = _to_float_array(c_probe)

        eff_means = bool(means or mean)
        eff_medians = bool(medians or median)
        eff_barstds = barstds if barstds is not None else barstd
        eff_boxstds = boxstds if boxstds is not None else boxstd
        eff_shadestds = shadestds if shadestds is not None else shadestd
        eff_fadestds = fadestds if fadestds is not None else fadestd
        eff_barpctiles = barpctiles if barpctiles is not None else barpctile
        eff_boxpctiles = boxpctiles if boxpctiles is not None else boxpctile
        eff_shadepctiles = shadepctiles if shadepctiles is not None else shadepctile
        eff_fadepctiles = fadepctiles if fadepctiles is not None else fadepctile

        def _scatter_mappable(vals: Any) -> Mappable:
            m_obj = self._resolve_2d_style(
                vals,
                cmap=raw_cmap,
                cmap_kw=cmap_kw,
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
            m_obj._array = np.asarray(vals, dtype=np.float64)
            m_obj._sizes = eff_s
            m_obj._edgecolors = (
                np.empty((0, 4), dtype=np.float64) if resolved_ec is None else None
            )
            return m_obj

        if _is_wcs_transform(transform) or _is_skycoord(x):
            tx = transform if transform is not None else (self._wcs_frame or "world")
            gx_pix, gy_pix = transform_xy_for_wcs(self, x, y, tx)
            mappable: Mappable | None = None
            if c_values is not None:
                mappable = _scatter_mappable(c_values)
                use_cmap: str | None = mappable.colormap
                use_vmin: float | None = mappable.vmin
                use_vmax: float | None = mappable.vmax
            else:
                use_cmap = (
                    self._register_cmap(raw_cmap, cmap_kw=cmap_kw)
                    if (raw_cmap is not None or cmap_kw)
                    else None
                )
                use_vmin, use_vmax = self._apply_norm_and_bounds(norm, vmin, vmax)
            use_col = (
                resolved_color
                if resolved_color is not None
                else (
                    call_colors[0]
                    if call_colors
                    else self._handle.next_cycle_color(self._id)
                )
            )
            lbl_str = (
                eff_label
                if isinstance(eff_label, str) or eff_label is None
                else str(eff_label)
            )
            self._handle.add_scatter(
                self._id,
                gx_pix,
                gy_pix,
                sizes=eff_s,
                color=use_col,
                c_values=c_values,
                colormap=use_cmap,
                vmin=use_vmin,
                vmax=use_vmax,
                marker=marker,
                edgecolor=resolved_ec,
                edgewidth=resolved_ew,
                alpha=eff_alpha,
                label=lbl_str,
                zorder=zorder,
            )
            self._maybe_add_guides(
                mappable,
                colorbar=colorbar,
                colorbar_kw=colorbar_kw,
                legend=legend,
                legend_kw=legend_kw,
            )
            return (
                mappable
                if mappable is not None
                else _ArtistHandle(
                    self,
                    kind="marker",
                    label=lbl_str,
                    color=use_col,
                    edgecolor=resolved_ec,
                    sizes=eff_s,
                    alpha=eff_alpha,
                )
            )

        has_stat_reduction = bool(eff_means or eff_medians) or any(
            v is not None and v is not False
            for v in (
                eff_barstds,
                eff_boxstds,
                eff_shadestds,
                eff_fadestds,
                eff_barpctiles,
                eff_boxpctiles,
                eff_shadepctiles,
                eff_fadepctiles,
            )
        )
        if data is None and hue is None and by is None and y is not None:
            y_arr = np.asarray(y)
            if y_arr.ndim == 2:
                y_2d = np.asarray(y_arr, dtype=np.float64)
                x_probe = np.asarray(x) if x is not None else None
                if has_stat_reduction:
                    if _auto_x_from_1arg:
                        x_num = np.arange(y_2d.shape[1], dtype=np.float64)
                        x_cats, x_dt = None, False
                    elif (
                        x_probe is None
                        or x_probe.ndim != 1
                        or x_probe.size != y_2d.shape[1]
                    ):
                        x_num = np.arange(y_2d.shape[0], dtype=np.float64)
                        x_cats, x_dt = None, False
                    else:
                        x_num, x_cats, x_dt = to_numeric_or_categorical(x)
                    self._apply_auto_axis_types(x_cats, None, x_dt, False)
                    if x is not None and (x_probe is None or x_probe.ndim != 2):
                        self._apply_temporal_x_ticks(x, x_num, x_dt)
                    use_col = (
                        resolved_color
                        if resolved_color is not None
                        else (
                            call_colors[0]
                            if call_colors
                            else self._handle.next_cycle_color(self._id)
                        )
                    )
                    center = self._draw_2d_stat_reduction(
                        x_num,
                        y_2d,
                        means=eff_means,
                        medians=eff_medians,
                        barstds=eff_barstds,
                        boxstds=eff_boxstds,
                        shadestds=eff_shadestds,
                        fadestds=eff_fadestds,
                        barpctiles=eff_barpctiles,
                        boxpctiles=eff_boxpctiles,
                        shadepctiles=eff_shadepctiles,
                        fadepctiles=eff_fadepctiles,
                        color=use_col,
                        alpha=eff_alpha,
                        zorder=zorder,
                    )
                    lbl_str = (
                        eff_label
                        if isinstance(eff_label, str) or eff_label is None
                        else str(eff_label)
                    )
                    self._handle.add_scatter(
                        self._id,
                        x_num,
                        center,
                        sizes=eff_s,
                        color=use_col,
                        c_values=None,
                        colormap=None,
                        vmin=None,
                        vmax=None,
                        marker=marker,
                        edgecolor=resolved_ec,
                        edgewidth=resolved_ew,
                        alpha=eff_alpha,
                        label=lbl_str,
                        zorder=zorder,
                    )
                    self._maybe_add_guides(
                        None,
                        colorbar=colorbar,
                        colorbar_kw=colorbar_kw,
                        legend=legend,
                        legend_kw=legend_kw,
                    )
                    return _ArtistHandle(
                        self,
                        kind="marker",
                        label=lbl_str,
                        color=use_col,
                        edgecolor=resolved_ec,
                        sizes=eff_s,
                        alpha=eff_alpha,
                    )
                else:
                    # 2D column iteration: scatter(X_2d, Y_2d, S_2d, C_2d) or scatter(Y_2d)
                    x_2d = (
                        np.asarray(x_probe, dtype=np.float64)
                        if (x_probe is not None and x_probe.ndim == 2)
                        else None
                    )
                    x_1d = (
                        np.arange(y_2d.shape[0], dtype=np.float64)
                        if (x_probe is None or x_2d is not None)
                        else np.asarray(x_probe, dtype=np.float64).ravel()
                    )
                    ncols = (
                        min(x_2d.shape[1], y_2d.shape[1])
                        if x_2d is not None
                        else y_2d.shape[1]
                    )
                    s_2d = (
                        np.asarray(eff_s, dtype=np.float64)
                        if (eff_s is not None and np.asarray(eff_s).ndim == 2)
                        else None
                    )
                    c_2d = (
                        c_values
                        if (
                            c_values is not None
                            and c_values.ndim == 2
                            and c_values.shape == y_2d.shape
                        )
                        else None
                    )
                    mappable = None
                    for col_idx in range(ncols):
                        cx = x_2d[:, col_idx] if x_2d is not None else x_1d
                        cy = y_2d[:, col_idx]
                        cyc_s = _sc_cycle_prop(
                            col_idx, "sizes", "s", "size", "markersize", "ms"
                        )
                        cs = (
                            s_2d[:, col_idx]
                            if s_2d is not None
                            else (
                                float(cyc_s)
                                if (eff_s is None and cyc_s is not None)
                                else eff_s
                            )
                        )
                        cc = c_2d[:, col_idx] if c_2d is not None else None
                        col_color = (
                            resolved_color
                            if resolved_color is not None
                            else _sc_cycle_prop(col_idx, "color")
                        )
                        col_mk = (
                            marker
                            if marker is not None
                            else _sc_cycle_prop(col_idx, "marker")
                        )
                        cyc_ec = _sc_cycle_prop(
                            col_idx, "edgecolors", "edgecolor", "ec", "markeredgecolor"
                        )
                        col_ec = (
                            resolved_ec
                            if resolved_ec is not None
                            else (
                                str(_coerce_single_color(cyc_ec))
                                if cyc_ec is not None
                                else None
                            )
                        )
                        col_ew = (
                            resolved_ew
                            if resolved_ew is not None
                            else _sc_cycle_prop(
                                col_idx, "linewidths", "linewidth", "lw"
                            )
                        )
                        if col_ec is not None and col_ew is None:
                            col_ew = 0.8
                        cyc_a = _sc_cycle_prop(col_idx, "alpha")
                        col_alpha = float(cyc_a) if cyc_a is not None else eff_alpha
                        if cc is not None:
                            mappable = _scatter_mappable(cc)
                            use_cmap = mappable.colormap
                            use_vmin = mappable.vmin
                            use_vmax = mappable.vmax
                        else:
                            use_cmap = (
                                self._register_cmap(raw_cmap, cmap_kw=cmap_kw)
                                if (raw_cmap is not None or cmap_kw)
                                else None
                            )
                            use_vmin, use_vmax = self._apply_norm_and_bounds(
                                norm, vmin, vmax
                            )
                        self._handle.add_scatter(
                            self._id,
                            cx,
                            cy,
                            sizes=cs,
                            color=col_color,
                            c_values=cc,
                            colormap=use_cmap,
                            vmin=use_vmin,
                            vmax=use_vmax,
                            marker=col_mk,
                            edgecolor=col_ec,
                            edgewidth=col_ew,
                            alpha=col_alpha,
                            label=eff_label
                            if (col_idx == 0 and isinstance(eff_label, str))
                            else None,
                            zorder=zorder,
                        )
                    self._maybe_add_guides(
                        mappable,
                        colorbar=colorbar,
                        colorbar_kw=colorbar_kw,
                        legend=legend,
                        legend_kw=legend_kw,
                    )
                    return (
                        mappable
                        if mappable is not None
                        else _ArtistHandle(
                            self,
                            kind="marker",
                            color=resolved_color,
                            edgecolor=resolved_ec,
                            sizes=eff_s,
                            alpha=eff_alpha,
                        )
                    )

        groups = extract_grouped_hue(data=data, x=x, y=y, hue=hue, by=by)
        mappable = None

        hue_masks: list[np.ndarray] | None = None
        if (hue is not None or by is not None) and (
            c_values is not None or (eff_s is not None and not np.isscalar(eff_s))
        ):
            hue_key = hue if hue is not None else by
            hue_arr = extract_1d_values(data=data, key_or_values=hue_key)
            hue_list = hue_arr.tolist()
            hue_levels = list(dict.fromkeys(hue_list))
            cand_masks = [
                np.array([v == lvl for v in hue_list], dtype=bool) for lvl in hue_levels
            ]
            if len(cand_masks) == len(groups):
                hue_masks = cand_masks

        if c_values is not None and hue_masks is not None:
            c_slices = [c_values[m] for m in hue_masks]
        else:
            c_slices = [c_values] * len(groups)

        if eff_s is not None and not np.isscalar(eff_s) and hue_masks is not None:
            s_full = _to_float_array(eff_s).ravel()
            if s_full.size == hue_masks[0].size:
                s_slices: list[Any] = [s_full[m] for m in hue_masks]
            else:
                s_slices = [eff_s] * len(groups)
        else:
            s_slices = [eff_s] * len(groups)

        last_color = resolved_color
        last_series_idx: int | None = None
        last_offsets: np.ndarray | None = None
        for idx, ((hue_label, grp), grp_c, grp_eff_s) in enumerate(
            zip(groups, c_slices, s_slices)
        ):
            gx = grp["x"]
            gy = grp["y"]
            if gx is None or gy is None:
                raise ValueError("scatter() requires both x and y data")
            x_num, x_cats, x_dt = to_numeric_or_categorical(gx)
            y_num, y_cats, y_dt = to_numeric_or_categorical(gy)
            self._apply_auto_axis_types(x_cats, y_cats, x_dt, y_dt)
            if gx is not None:
                self._apply_temporal_x_ticks(gx, x_num, x_dt)

            x_arr_f = _to_float_array(x_num).ravel()
            y_arr_f = _to_float_array(y_num).ravel()

            grp_label = (
                str(hue_label)
                if hue_label is not None
                else (
                    eff_label
                    if isinstance(eff_label, str) or eff_label is None
                    else str(eff_label)
                )
            )
            grp_color = (
                resolved_color
                if resolved_color is not None
                else _sc_cycle_prop(idx, "color")
            )
            grp_mk = marker if marker is not None else _sc_cycle_prop(idx, "marker")
            cyc_ec = _sc_cycle_prop(
                idx, "edgecolors", "edgecolor", "ec", "markeredgecolor"
            )
            grp_ec = (
                resolved_ec
                if resolved_ec is not None
                else (str(_coerce_single_color(cyc_ec)) if cyc_ec is not None else None)
            )
            grp_ew = (
                resolved_ew
                if resolved_ew is not None
                else _sc_cycle_prop(idx, "linewidths", "linewidth", "lw")
            )
            if grp_ec is not None and grp_ew is None:
                grp_ew = 0.8
            cyc_s = _sc_cycle_prop(idx, "sizes", "s", "size", "markersize", "ms")
            grp_s = (
                float(cyc_s) if (grp_eff_s is None and cyc_s is not None) else grp_eff_s
            )
            cyc_a = _sc_cycle_prop(idx, "alpha")
            grp_alpha = float(cyc_a) if cyc_a is not None else eff_alpha
            last_color = grp_color

            # Handle 2D (N, 3|4) RGB/RGBA color array passed via c=
            eff_grp_c = grp_c
            if (
                grp_c is not None
                and grp_c.ndim == 2
                and grp_c.shape[0] == x_arr_f.size
                and grp_c.shape[1] in (3, 4)
            ):
                eff_grp_c = None
                import warnings as _warnings

                _warnings.warn(
                    "scatter() received RGB(A) color array for c=; ignoring cmap.",
                    UserWarning,
                    stacklevel=2,
                )
                s_vec = (
                    np.broadcast_to(_to_float_array(grp_s).ravel(), (x_arr_f.size,))
                    if grp_s is not None and np.asarray(grp_s).size == x_arr_f.size
                    else None
                )
                by_hex: dict[tuple[str, float], list[int]] = {}
                for pi in range(x_arr_f.size):
                    row = grp_c[pi]
                    a_i = (
                        float(row[3]) * grp_alpha if grp_c.shape[1] == 4 else grp_alpha
                    )
                    hx = rgba_to_hex(
                        (float(row[0]), float(row[1]), float(row[2])),
                        include_alpha=False,
                    )
                    by_hex.setdefault((hx, round(a_i, 4)), []).append(pi)
                last_series_idx = self._current_series_count()
                last_offsets = (
                    np.column_stack([x_arr_f, y_arr_f])
                    if x_arr_f.size > 0
                    else np.empty((0, 2))
                )
                for k_i, ((hx, a_i), pt_idxs) in enumerate(by_hex.items()):
                    sub_s = s_vec[pt_idxs] if s_vec is not None else grp_s
                    self._handle.add_scatter(
                        self._id,
                        x_arr_f[pt_idxs],
                        y_arr_f[pt_idxs],
                        sizes=sub_s,
                        color=hx,
                        c_values=None,
                        colormap=None,
                        vmin=None,
                        vmax=None,
                        marker=grp_mk,
                        edgecolor=grp_ec,
                        edgewidth=grp_ew,
                        alpha=float(a_i),
                        label=grp_label if k_i == 0 else None,
                        zorder=zorder,
                    )
                continue

            # Handle per-point string color list (e.g. c=["red", "blue", ...])
            if (
                per_point_str_colors is not None
                and len(per_point_str_colors) == x_arr_f.size
                and eff_grp_c is None
            ):
                s_vec = (
                    np.broadcast_to(_to_float_array(grp_s).ravel(), (x_arr_f.size,))
                    if grp_s is not None and np.asarray(grp_s).size == x_arr_f.size
                    else None
                )
                by_col: dict[str, list[int]] = {}
                for pi, c_str in enumerate(per_point_str_colors):
                    by_col.setdefault(c_str, []).append(pi)
                last_series_idx = self._current_series_count()
                last_offsets = (
                    np.column_stack([x_arr_f, y_arr_f])
                    if x_arr_f.size > 0
                    else np.empty((0, 2))
                )
                for k_i, (c_str, pt_idxs) in enumerate(by_col.items()):
                    sub_s = s_vec[pt_idxs] if s_vec is not None else grp_s
                    self._handle.add_scatter(
                        self._id,
                        x_arr_f[pt_idxs],
                        y_arr_f[pt_idxs],
                        sizes=sub_s,
                        color=c_str,
                        c_values=None,
                        colormap=None,
                        vmin=None,
                        vmax=None,
                        marker=grp_mk,
                        edgecolor=grp_ec,
                        edgewidth=grp_ew,
                        alpha=grp_alpha,
                        label=grp_label if k_i == 0 else None,
                        zorder=zorder,
                    )
                continue

            # inbounds=True: compute auto vmin/vmax (and unset axis limits) only from in-bounds points
            eff_inbounds = bool(inbounds) if inbounds is not None else False
            c_for_style = eff_grp_c
            if eff_inbounds and (self._user_xlim or self._user_ylim):
                ib_mask = np.isfinite(x_arr_f) & np.isfinite(y_arr_f)
                if self._user_xlim:
                    xlo, xhi = self.get_xlim()
                    lo_x, hi_x = min(xlo, xhi), max(xlo, xhi)
                    ib_mask &= (x_arr_f >= lo_x) & (x_arr_f <= hi_x)
                if self._user_ylim:
                    ylo, yhi = self.get_ylim()
                    lo_y, hi_y = min(ylo, yhi), max(ylo, yhi)
                    ib_mask &= (y_arr_f >= lo_y) & (y_arr_f <= hi_y)
                if np.any(ib_mask):
                    if eff_grp_c is not None and eff_grp_c.size == ib_mask.size:
                        c_for_style = eff_grp_c[ib_mask]
                    if self._user_xlim and not self._user_ylim:
                        sub_y = y_arr_f[ib_mask]
                        ymin_ib, ymax_ib = float(np.min(sub_y)), float(np.max(sub_y))
                        pad_y = 0.05 * max(1e-12, ymax_ib - ymin_ib)
                        self._handle.format_axes(
                            self._id, ylim=(ymin_ib - pad_y, ymax_ib + pad_y)
                        )
                    elif self._user_ylim and not self._user_xlim:
                        sub_x = x_arr_f[ib_mask]
                        xmin_ib, xmax_ib = float(np.min(sub_x)), float(np.max(sub_x))
                        pad_x = 0.05 * max(1e-12, xmax_ib - xmin_ib)
                        self._handle.format_axes(
                            self._id, xlim=(xmin_ib - pad_x, xmax_ib + pad_x)
                        )

            if eff_grp_c is not None:
                mappable = _scatter_mappable(c_for_style)
                use_cmap = mappable.colormap
                use_vmin = mappable.vmin
                use_vmax = mappable.vmax
            else:
                use_cmap = (
                    self._register_cmap(raw_cmap, cmap_kw=cmap_kw)
                    if (raw_cmap is not None or cmap_kw)
                    else None
                )
                use_vmin, use_vmax = self._apply_norm_and_bounds(norm, vmin, vmax)

            # Filter NaN pairs so NaN points don't bloat auto limits or serialize as null,
            # while recording original row count/indices for NaN-aware linked brushing.
            fin_xy = np.isfinite(x_arr_f) & np.isfinite(y_arr_f)
            scatter_source_len: int | None = None
            scatter_source_indices: list[int] | None = None
            if x_arr_f.size > 0 and not np.all(fin_xy):
                scatter_source_len = int(x_arr_f.size)
                scatter_source_indices = [int(i) for i in np.flatnonzero(fin_xy)]
                x_emit = x_arr_f[fin_xy]
                y_emit = y_arr_f[fin_xy]
                c_emit = (
                    eff_grp_c[fin_xy]
                    if (eff_grp_c is not None and eff_grp_c.size == fin_xy.size)
                    else eff_grp_c
                )
                s_emit = (
                    np.asarray(grp_s, dtype=np.float64).ravel()[fin_xy]
                    if (grp_s is not None and np.asarray(grp_s).size == fin_xy.size)
                    else grp_s
                )
            else:
                x_emit, y_emit, c_emit, s_emit = x_arr_f, y_arr_f, eff_grp_c, grp_s

            last_series_idx = self._current_series_count()
            last_offsets = (
                np.column_stack([x_emit, y_emit])
                if x_emit.size > 0
                else np.empty((0, 2))
            )
            eff_ew_f = None if grp_ew is None else float(np.asarray(grp_ew).ravel()[0])
            eff_alpha_f = (
                float(np.asarray(grp_alpha).ravel()[0])
                if grp_alpha is not None
                else 1.0
            )
            s_arg = (
                float(np.asarray(s_emit, dtype=np.float64).ravel()[0])
                if (isinstance(s_emit, np.ndarray) and s_emit.size == 1)
                else s_emit
            )
            self._handle.add_scatter(
                self._id,
                x_emit,
                y_emit,
                sizes=s_arg,
                color=grp_color,
                c_values=c_emit,
                colormap=use_cmap,
                vmin=use_vmin,
                vmax=use_vmax,
                marker=grp_mk,
                edgecolor=grp_ec,
                edgewidth=eff_ew_f,
                alpha=eff_alpha_f,
                label=grp_label,
                zorder=zorder,
                source_len=scatter_source_len,
                source_indices=scatter_source_indices,
            )

        self._maybe_add_guides(
            mappable,
            colorbar=colorbar,
            colorbar_kw=colorbar_kw,
            legend=legend,
            legend_kw=legend_kw,
        )
        if mappable is not None:
            return mappable
        handle = _ArtistHandle(
            self,
            kind="marker",
            label=eff_label
            if isinstance(eff_label, str) or eff_label is None
            else str(eff_label),
            color=last_color,
            edgecolor=resolved_ec,
            sizes=eff_s,
            alpha=eff_alpha,
            series_idx=last_series_idx,
            offsets=last_offsets,
        )
        self.collections.append(handle)
        return handle

    def scatterx(self, y: Any, x: Any = None, **kwargs: Any) -> Mappable | Axes:
        """Plot a 2D scatter plot with swapped positional order `(y, x)` (or `(y,)` with `x = arange(len(y))`)."""
        if x is None:
            y_arr = np.asarray(y)
            x_arr = np.arange(len(y_arr), dtype=np.float64)
            return self.scatter(x_arr, y, **kwargs)
        return self.scatter(x, y, **kwargs)

    def _bar_impl(
        self,
        pos_arg: Any,
        val_arg: Any,
        width: Any,
        bottom: Any,
        horizontal: bool,
        data: Any,
        hue: Any,
        by: Any,
        color: Any,
        edgecolor: Any,
        edgewidth: float | None,
        alpha: Any,
        label: Any,
        tick_label: list[str] | None,
        zorder: int | None,
        hatch: Any = None,
        stacked: bool = False,
        negpos: bool = False,
        negcolor: str | None = None,
        poscolor: str | None = None,
        call_colors: list[str] | None = None,
        absolute_width: bool | None = None,
        bar_labels: Any = None,
        bar_labels_kw: Mapping[str, Any] | None = None,
        align: str = "center",
        autoformat: bool = True,
    ) -> _ArtistList:
        # Support 1-arg bar(values) when height/width omitted
        auto_val_label: str | None = None
        if val_arg is None and pos_arg is not None:
            if data is None:
                val_arg = pos_arg
                pos_arg = None
            elif isinstance(pos_arg, str) and hasattr(data, "__getitem__"):
                try:
                    auto_val_label = str(pos_arg)
                    col_series = data[pos_arg]
                    val_arg = np.asarray(col_series, dtype=np.float64)
                    if hasattr(data, "index"):
                        pos_arg = list(data.index)
                    else:
                        pos_arg = None
                    data = None
                except Exception:
                    pass
        if autoformat and auto_val_label:
            if horizontal:
                self._apply_autoformat_labels(auto_val_label, None)
            else:
                self._apply_autoformat_labels(None, auto_val_label)

        # Extract DataFrame index as category labels when passing a DataFrame directly
        df_index_cats: list[str] | None = None
        if (
            data is None
            and pos_arg is None
            and val_arg is not None
            and hasattr(val_arg, "index")
        ):
            try:
                idx_vals = list(val_arg.index)
                if idx_vals and any(isinstance(v, str) for v in idx_vals):
                    df_index_cats = [str(v) for v in idx_vals]
            except Exception:
                pass

        # Coerce 3/4-tuple RGBA single color cleanly (e.g. from Seaborn histplot)
        if (
            isinstance(color, (tuple, list, np.ndarray))
            and not isinstance(color, str)
            and len(color) in (3, 4)
            and all(isinstance(v, (int, float, np.number)) for v in color)
        ):
            if len(color) == 4 and np.isscalar(alpha):
                alpha = float(color[3]) * float(alpha)
            color = rgba_to_hex(tuple(float(v) for v in color[:3]), include_alpha=False)
        if (
            isinstance(edgecolor, (tuple, list, np.ndarray))
            and not isinstance(edgecolor, str)
            and len(edgecolor) in (3, 4)
            and all(isinstance(v, (int, float, np.number)) for v in edgecolor)
        ):
            edgecolor = rgba_to_hex(
                tuple(float(v) for v in edgecolor[:3]), include_alpha=False
            )

        eff_abs_width = absolute_width
        if eff_abs_width is None and (
            str(align).strip().lower() == "edge" or not np.isscalar(width)
        ):
            eff_abs_width = True

        def _eff_bar_width(base_w: float, pos_arr: np.ndarray) -> float:
            if eff_abs_width is not True and pos_arr.size >= 2:
                diffs = np.abs(np.diff(np.sort(pos_arr)))
                pos_diffs = diffs[diffs > 1e-12]
                if pos_diffs.size > 0:
                    return float(base_w) * float(np.median(pos_diffs))
            return float(base_w)

        scalar_width = (
            float(width)
            if np.isscalar(width)
            else float(np.nanmean(np.asarray(width, dtype=np.float64)))
        )
        scalar_alpha = (
            float(alpha)
            if np.isscalar(alpha)
            else float(np.nanmean(np.asarray(alpha, dtype=np.float64)))
        )
        scalar_color = color if (color is None or isinstance(color, str)) else None
        scalar_ec = (
            edgecolor if (edgecolor is None or isinstance(edgecolor, str)) else None
        )
        scalar_hatch = (
            _normalize_hatch(hatch)
            if (hatch is None or isinstance(hatch, str))
            else None
        )

        groups = extract_grouped_hue(data=data, x=pos_arg, y=val_arg, hue=hue, by=by)
        has_hue = (hue is not None) or (by is not None)
        bar_handles: list[_ArtistHandle] = []

        if has_hue and len(groups) > 0:
            raw_pos, _ = extract_xy(data=data, x=pos_arg, y=val_arg)
            if raw_pos is None:
                raise ValueError(
                    "bar() requires position coordinates when using hue/by"
                )
            is_cat = is_categorical_array(raw_pos)
            ordered_cats: list[str] | None = None
            if is_cat:
                _, ordered_cats = encode_categories_with_order(raw_pos)
                base_positions = list(range(len(ordered_cats)))
                if horizontal:
                    self._handle.format_axes(
                        self._id,
                        yticks=base_positions,
                        yticklabels=ordered_cats,
                    )
                else:
                    self._handle.format_axes(
                        self._id,
                        xticks=base_positions,
                        xticklabels=ordered_cats,
                    )

            if stacked:
                pos_accum: dict[float, float] = {}
                neg_accum: dict[float, float] = {}
                for idx, (hue_label, grp) in enumerate(groups):
                    gx = grp["x"]
                    gy = grp["y"]
                    if gx is None or gy is None:
                        raise ValueError(
                            "bar() requires both category/position and height/width data"
                        )
                    if is_cat:
                        pos_num, _ = encode_categories_with_order(gx, ordered_cats)
                    else:
                        pos_num, _, _ = to_numeric_or_categorical(gx)
                    pos_arr = np.asarray(pos_num, dtype=np.float64)
                    val_num, _, _ = to_numeric_or_categorical(gy)
                    base_arr = (
                        np.zeros(val_num.size, dtype=np.float64)
                        if bottom is None
                        else np.broadcast_to(
                            np.asarray(bottom, dtype=np.float64), val_num.shape
                        ).copy()
                    )
                    grp_bottoms = np.empty(val_num.size, dtype=np.float64)
                    for i in range(val_num.size):
                        pk = float(pos_arr[i])
                        vi = float(val_num[i])
                        if vi >= 0.0:
                            cur = pos_accum.get(pk, float(base_arr[i]))
                            grp_bottoms[i] = cur
                            pos_accum[pk] = cur + vi
                        else:
                            cur = neg_accum.get(pk, float(base_arr[i]))
                            grp_bottoms[i] = cur
                            neg_accum[pk] = cur + vi
                    grp_col = (
                        scalar_color
                        if scalar_color is not None
                        else (
                            call_colors[idx % len(call_colors)] if call_colors else None
                        )
                    )
                    grp_lbl = (
                        str(hue_label)
                        if hue_label is not None
                        else (
                            label
                            if isinstance(label, str) or label is None
                            else str(label)
                        )
                    )
                    self._handle.add_bar(
                        self._id,
                        pos_arr,
                        val_num,
                        width=_eff_bar_width(scalar_width, pos_arr),
                        bottoms=grp_bottoms,
                        horizontal=horizontal,
                        color=grp_col,
                        edgecolor=scalar_ec,
                        edgewidth=edgewidth,
                        alpha=scalar_alpha,
                        label=grp_lbl,
                        category_labels=None,
                        zorder=zorder,
                        hatch=scalar_hatch,
                    )
                    bar_handles.append(
                        _ArtistHandle(
                            self,
                            kind="patch",
                            label=grp_lbl,
                            color=grp_col,
                            alpha=scalar_alpha,
                        )
                    )
                return _ArtistList(self, bar_handles)

            offsets, dodged_w = compute_dodged_offsets(len(groups), scalar_width)
            for idx, (hue_label, grp) in enumerate(groups):
                gx = grp["x"]
                gy = grp["y"]
                if gx is None or gy is None:
                    raise ValueError(
                        "bar() requires both category/position and height/width data"
                    )
                if is_cat:
                    pos_num, _ = encode_categories_with_order(gx, ordered_cats)
                else:
                    pos_num, _, _ = to_numeric_or_categorical(gx)
                pos_dodged = np.asarray(pos_num, dtype=np.float64) + offsets[idx]
                val_num, _, _ = to_numeric_or_categorical(gy)
                grp_col = (
                    scalar_color
                    if scalar_color is not None
                    else (call_colors[idx % len(call_colors)] if call_colors else None)
                )
                grp_lbl = (
                    str(hue_label)
                    if hue_label is not None
                    else (
                        label if isinstance(label, str) or label is None else str(label)
                    )
                )
                self._handle.add_bar(
                    self._id,
                    pos_dodged,
                    val_num,
                    width=dodged_w,
                    bottoms=bottom,
                    horizontal=horizontal,
                    color=grp_col,
                    edgecolor=scalar_ec,
                    edgewidth=edgewidth,
                    alpha=scalar_alpha,
                    label=grp_lbl,
                    category_labels=None,
                    zorder=zorder,
                    hatch=scalar_hatch,
                )
                bar_handles.append(
                    _ArtistHandle(
                        self,
                        kind="patch",
                        label=grp_lbl,
                        color=grp_col,
                        alpha=scalar_alpha,
                    )
                )
            return _ArtistList(self, bar_handles)

        # Handle 2D val_arg directly (no data/hue)
        if data is None and val_arg is not None:
            val_raw = np.asarray(val_arg)
            if val_raw.ndim == 2:
                mat = np.asarray(val_raw, dtype=np.float64)
                nrows, ncols = mat.shape
                if pos_arg is None:
                    pos_num = np.arange(nrows, dtype=np.float64)
                    cats, pos_dt = df_index_cats, False
                else:
                    pos_num, cats, pos_dt = to_numeric_or_categorical(pos_arg)
                final_cats = tick_label if tick_label is not None else cats
                if horizontal:
                    self._apply_auto_axis_types(None, final_cats, False, pos_dt)
                else:
                    self._apply_auto_axis_types(final_cats, None, pos_dt, False)
                lbls = (
                    list(label)
                    if isinstance(label, (list, tuple))
                    else [label if i == 0 else None for i in range(ncols)]
                )
                eff_w_2d = _eff_bar_width(
                    scalar_width, np.asarray(pos_num, dtype=np.float64)
                )
                if stacked:
                    base_init = (
                        np.zeros(nrows, dtype=np.float64)
                        if bottom is None
                        else np.broadcast_to(
                            np.asarray(bottom, dtype=np.float64), (nrows,)
                        ).copy()
                    )
                    pos_cum = base_init.copy()
                    neg_cum = base_init.copy()
                    for j in range(ncols):
                        col_vals = mat[:, j]
                        col_bottoms = np.where(col_vals >= 0.0, pos_cum, neg_cum)
                        pos_cum = np.where(col_vals >= 0.0, pos_cum + col_vals, pos_cum)
                        neg_cum = np.where(col_vals < 0.0, neg_cum + col_vals, neg_cum)
                        col_col = (
                            scalar_color
                            if scalar_color is not None
                            else (
                                call_colors[j % len(call_colors)]
                                if call_colors
                                else None
                            )
                        )
                        col_lbl = lbls[j] if j < len(lbls) else None
                        self._handle.add_bar(
                            self._id,
                            pos_num,
                            col_vals,
                            width=eff_w_2d,
                            bottoms=col_bottoms,
                            horizontal=horizontal,
                            color=col_col,
                            edgecolor=scalar_ec,
                            edgewidth=edgewidth,
                            alpha=scalar_alpha,
                            label=str(col_lbl) if col_lbl is not None else None,
                            category_labels=final_cats if j == 0 else None,
                            zorder=zorder,
                            hatch=scalar_hatch,
                        )
                        bar_handles.append(
                            _ArtistHandle(
                                self,
                                kind="patch",
                                label=str(col_lbl) if col_lbl is not None else None,
                                color=col_col,
                                alpha=scalar_alpha,
                            )
                        )
                else:
                    offsets, dodged_w = compute_dodged_offsets(ncols, eff_w_2d)
                    for j in range(ncols):
                        col_col = (
                            scalar_color
                            if scalar_color is not None
                            else (
                                call_colors[j % len(call_colors)]
                                if call_colors
                                else None
                            )
                        )
                        col_lbl = lbls[j] if j < len(lbls) else None
                        self._handle.add_bar(
                            self._id,
                            np.asarray(pos_num, dtype=np.float64) + offsets[j],
                            mat[:, j],
                            width=dodged_w,
                            bottoms=bottom,
                            horizontal=horizontal,
                            color=col_col,
                            edgecolor=scalar_ec,
                            edgewidth=edgewidth,
                            alpha=scalar_alpha,
                            label=str(col_lbl) if col_lbl is not None else None,
                            category_labels=final_cats if j == 0 else None,
                            zorder=zorder,
                            hatch=scalar_hatch,
                        )
                        bar_handles.append(
                            _ArtistHandle(
                                self,
                                kind="patch",
                                label=str(col_lbl) if col_lbl is not None else None,
                                color=col_col,
                                alpha=scalar_alpha,
                            )
                        )
                return _ArtistList(self, bar_handles)

        gx, gy = extract_xy(data=data, x=pos_arg, y=val_arg)
        if gy is None:
            raise ValueError("bar() requires bar values")
        if gx is None:
            gx = np.arange(len(gy), dtype=np.float64)
        pos_num, cats, pos_dt = to_numeric_or_categorical(gx)
        val_num, _, val_dt = to_numeric_or_categorical(gy)
        final_cats = (
            tick_label
            if tick_label is not None
            else (cats if cats is not None else df_index_cats)
        )
        if horizontal:
            self._apply_auto_axis_types(None, final_cats, val_dt, pos_dt)
        else:
            self._apply_auto_axis_types(final_cats, None, pos_dt, val_dt)

        pos_arr = np.asarray(pos_num, dtype=np.float64)
        val_arr = np.asarray(val_num, dtype=np.float64)
        eff_w = _eff_bar_width(scalar_width, pos_arr)
        is_edge_align = str(align).strip().lower() == "edge"
        if is_edge_align and pos_arr.size > 0:
            if not np.isscalar(width):
                w_shift = np.broadcast_to(
                    np.asarray(width, dtype=np.float64).ravel(), (pos_arr.size,)
                )
                pos_arr = pos_arr + 0.5 * w_shift
            else:
                pos_arr = pos_arr + 0.5 * eff_w

        # Support vector per-bar properties (width, color, edgecolor, alpha, hatch)
        has_vec_prop = any(
            isinstance(v, (list, tuple, np.ndarray))
            for v in (width, color, edgecolor, alpha, hatch)
        )
        if has_vec_prop and not negpos and pos_arr.size > 0:
            n_bars = pos_arr.size
            w_seq = (
                np.broadcast_to(np.asarray(width, dtype=np.float64), (n_bars,))
                if isinstance(width, (list, tuple, np.ndarray))
                else np.full(n_bars, eff_w, dtype=np.float64)
            )
            a_seq = (
                np.broadcast_to(np.asarray(alpha, dtype=np.float64), (n_bars,))
                if isinstance(alpha, (list, tuple, np.ndarray))
                else np.full(n_bars, scalar_alpha, dtype=np.float64)
            )
            c_seq = (
                list(color)
                if isinstance(color, (list, tuple, np.ndarray))
                else [scalar_color] * n_bars
            )
            ec_seq = (
                list(edgecolor)
                if isinstance(edgecolor, (list, tuple, np.ndarray))
                else [scalar_ec] * n_bars
            )
            h_seq = (
                list(hatch)
                if isinstance(hatch, (list, tuple, np.ndarray))
                else [scalar_hatch] * n_bars
            )
            bot_arr = (
                None
                if bottom is None
                else np.broadcast_to(np.asarray(bottom, dtype=np.float64), (n_bars,))
            )
            default_col = (
                call_colors[0]
                if call_colors
                else self._handle.next_cycle_color(self._id)
            )
            emitted_any = False
            for i in range(n_bars):
                if not (
                    np.isfinite(pos_arr[i])
                    and np.isfinite(val_arr[i])
                    and np.isfinite(w_seq[i])
                ):
                    continue
                if bot_arr is not None and not np.isfinite(bot_arr[i]):
                    continue
                ci = c_seq[i % len(c_seq)]
                if isinstance(ci, (list, tuple, np.ndarray)) and len(ci) in (3, 4):
                    ci = rgba_to_hex(
                        tuple(float(v) for v in ci), include_alpha=(len(ci) == 4)
                    )
                elif ci is None:
                    ci = default_col
                else:
                    ci = str(ci)
                eci = ec_seq[i % len(ec_seq)]
                eci_str = None if eci is None else str(eci)
                hi = h_seq[i % len(h_seq)]
                hi_str = _normalize_hatch(hi)
                self._handle.add_bar(
                    self._id,
                    pos_arr[i : i + 1],
                    val_arr[i : i + 1],
                    width=float(w_seq[i]),
                    bottoms=bot_arr[i : i + 1] if bot_arr is not None else None,
                    horizontal=horizontal,
                    color=ci,
                    edgecolor=eci_str,
                    edgewidth=edgewidth,
                    alpha=float(a_seq[i]),
                    label=(
                        label if isinstance(label, str) or label is None else str(label)
                    )
                    if not emitted_any
                    else None,
                    category_labels=final_cats if not emitted_any else None,
                    zorder=zorder,
                    hatch=hi_str,
                )
                emitted_any = True
            if bar_labels:
                bl_kw = dict(bar_labels_kw) if bar_labels_kw is not None else {}
                if isinstance(bar_labels, str):
                    bl_kw.setdefault("fmt", bar_labels)
                self.bar_label(pos_arr, val_arr, horizontal=horizontal, **bl_kw)
            bar_handles.append(
                _ArtistHandle(
                    self,
                    kind="patch",
                    label=label
                    if isinstance(label, str) or label is None
                    else str(label),
                    color=default_col,
                    alpha=scalar_alpha,
                )
            )
            return _ArtistList(self, bar_handles)

        if negpos:
            pos_col = poscolor if poscolor is not None else "#d62728"
            neg_col = negcolor if negcolor is not None else "#1f77b4"
            bot_arr = (
                None
                if bottom is None
                else np.broadcast_to(
                    np.asarray(bottom, dtype=np.float64), val_arr.shape
                )
            )
            pos_mask = val_arr >= 0.0
            neg_mask = val_arr < 0.0
            if np.any(pos_mask):
                self._handle.add_bar(
                    self._id,
                    pos_arr[pos_mask],
                    val_arr[pos_mask],
                    width=eff_w,
                    bottoms=bot_arr[pos_mask] if bot_arr is not None else None,
                    horizontal=horizontal,
                    color=pos_col,
                    edgecolor=scalar_ec,
                    edgewidth=edgewidth,
                    alpha=scalar_alpha,
                    label=label
                    if isinstance(label, str) or label is None
                    else str(label),
                    category_labels=None,
                    zorder=zorder,
                    hatch=scalar_hatch,
                )
            if np.any(neg_mask):
                self._handle.add_bar(
                    self._id,
                    pos_arr[neg_mask],
                    val_arr[neg_mask],
                    width=eff_w,
                    bottoms=bot_arr[neg_mask] if bot_arr is not None else None,
                    horizontal=horizontal,
                    color=neg_col,
                    edgecolor=scalar_ec,
                    edgewidth=edgewidth,
                    alpha=scalar_alpha,
                    label=None
                    if np.any(pos_mask)
                    else (
                        label if isinstance(label, str) or label is None else str(label)
                    ),
                    category_labels=None,
                    zorder=zorder,
                    hatch=scalar_hatch,
                )
            if bar_labels:
                bl_kw = dict(bar_labels_kw) if bar_labels_kw is not None else {}
                if isinstance(bar_labels, str):
                    bl_kw.setdefault("fmt", bar_labels)
                self.bar_label(pos_arr, val_arr, horizontal=horizontal, **bl_kw)
            bar_handles.append(
                _ArtistHandle(
                    self,
                    kind="patch",
                    label=label
                    if isinstance(label, str) or label is None
                    else str(label),
                    color=pos_col,
                    alpha=scalar_alpha,
                )
            )
            return _ArtistList(self, bar_handles)

        use_col = (
            scalar_color
            if scalar_color is not None
            else (call_colors[0] if call_colors else None)
        )
        bot_arr_scalar = (
            None
            if bottom is None
            else np.broadcast_to(np.asarray(bottom, dtype=np.float64), val_arr.shape)
        )
        finite_bar_mask = np.isfinite(pos_arr) & np.isfinite(val_arr)
        if bot_arr_scalar is not None:
            finite_bar_mask = finite_bar_mask & np.isfinite(bot_arr_scalar)
        if not np.all(finite_bar_mask):
            emit_pos = pos_arr[finite_bar_mask]
            emit_val = val_arr[finite_bar_mask]
            emit_bot = (
                bot_arr_scalar[finite_bar_mask] if bot_arr_scalar is not None else None
            )
            emit_cats = (
                [c for c, keep in zip(final_cats, finite_bar_mask) if keep]
                if final_cats is not None and len(final_cats) == len(finite_bar_mask)
                else final_cats
            )
        else:
            emit_pos = pos_arr
            emit_val = val_arr
            emit_bot = bottom
            emit_cats = final_cats
        if emit_pos.size > 0:
            self._handle.add_bar(
                self._id,
                emit_pos,
                emit_val,
                width=eff_w,
                bottoms=emit_bot,
                horizontal=horizontal,
                color=use_col,
                edgecolor=scalar_ec,
                edgewidth=edgewidth,
                alpha=scalar_alpha,
                label=label if isinstance(label, str) or label is None else str(label),
                category_labels=emit_cats,
                zorder=zorder,
                hatch=scalar_hatch,
            )
        if bar_labels:
            bl_kw = dict(bar_labels_kw) if bar_labels_kw is not None else {}
            if isinstance(bar_labels, str):
                bl_kw.setdefault("fmt", bar_labels)
            self.bar_label(pos_arr, val_arr, horizontal=horizontal, **bl_kw)
        bar_handles.append(
            _ArtistHandle(
                self,
                kind="patch",
                label=label if isinstance(label, str) or label is None else str(label),
                color=use_col,
                alpha=scalar_alpha,
            )
        )
        return _ArtistList(self, bar_handles)

    def _draw_bar_errorbars(
        self,
        pos_arg: Any,
        val_arg: Any,
        bottom: Any,
        err: Any,
        horizontal: bool,
        ecolor: str = "#22252A",
        elinewidth: float = 1.25,
    ) -> None:
        if err is None:
            return
        gx, gy = extract_xy(data=None, x=pos_arg, y=val_arg)
        if gy is None:
            return
        if gx is None:
            gx = np.arange(len(gy), dtype=np.float64)
        pos_num, _, _ = to_numeric_or_categorical(gx)
        val_num, _, _ = to_numeric_or_categorical(gy)
        base = (
            np.zeros_like(val_num, dtype=np.float64)
            if bottom is None
            else np.broadcast_to(np.asarray(bottom, dtype=np.float64), val_num.shape)
        )
        tops = base + val_num
        err_arr = np.asarray(err, dtype=np.float64)
        if err_arr.ndim == 2 and err_arr.shape[0] == 2:
            lo = tops - err_arr[0]
            hi = tops + err_arr[1]
        else:
            eb = np.broadcast_to(err_arr.ravel(), val_num.shape)
            lo = tops - eb
            hi = tops + eb
        if horizontal:
            stem_t = 0.015
            for p_i, lo_i, hi_i in zip(pos_num, lo, hi):
                if np.isfinite(p_i) and np.isfinite(lo_i) and np.isfinite(hi_i):
                    self.add_rect(
                        float(lo_i),
                        float(p_i) - 0.5 * stem_t,
                        max(1e-9, float(hi_i - lo_i)),
                        stem_t,
                        facecolor=ecolor,
                        edgecolor=ecolor,
                        edgewidth=0.0,
                        alpha=1.0,
                    )
        else:
            stem_w = max(1e-4, 0.028)
            for p_i, lo_i, hi_i in zip(pos_num, lo, hi):
                if np.isfinite(p_i) and np.isfinite(lo_i) and np.isfinite(hi_i):
                    self.add_rect(
                        float(p_i) - 0.5 * stem_w,
                        float(lo_i),
                        stem_w,
                        max(1e-9, float(hi_i - lo_i)),
                        facecolor=ecolor,
                        edgecolor=ecolor,
                        edgewidth=0.0,
                        alpha=1.0,
                    )

    def bar(
        self,
        x: Any = None,
        height: Any = None,
        width: Any = 0.8,
        bottom: Any = None,
        *,
        y: Any = None,
        yerr: Any = None,
        ecolor: str = "#22252A",
        elinewidth: float = 1.25,
        data: Any = None,
        hue: Any = None,
        by: Any = None,
        color: Any = None,
        fc: Any = None,
        facecolor: Any = None,
        edgecolor: Any = None,
        ec: Any = None,
        edgewidth: float | None = None,
        linewidth: float | None = None,
        lw: float | None = None,
        alpha: Any = 1.0,
        label: Any = None,
        labels: Any = None,
        tick_label: list[str] | None = None,
        zorder: int | None = None,
        hatch: Any = None,
        hatches: Any = None,
        stacked: bool = False,
        stack: bool = False,
        negpos: bool = False,
        negcolor: str | None = None,
        poscolor: str | None = None,
        absolute_width: bool | None = None,
        bar_labels: Any = None,
        bar_labels_kw: Mapping[str, Any] | None = None,
        autoformat: bool = True,
        mean: bool = False,
        median: bool = False,
        means: bool = False,
        medians: bool = False,
        cycle: Any = None,
        cycle_kw: dict[str, Any] | None = None,
        colorbar: Any = None,
        colorbar_kw: dict[str, Any] | None = None,
        legend: Any = None,
        legend_kw: dict[str, Any] | None = None,
        **extra_kwargs: Any,
    ) -> _ArtistList:
        """Draw vertical bars with optional dodging, stacking, error bars, and value labels.

        Parameters
        ----------
        x : array-like, optional
            Bar x positions or category labels.
        height : array-like, optional
            Bar heights (or 2D array for grouped/stacked bars).
        width : float, default 0.8
            Bar width in data units (or relative width when grouped).
        yerr : array-like, optional
            Symmetric or asymmetric vertical error bars.
        stacked, negpos : bool, default False
            Stack multiple series or color positive/negative bars distinctly.

        Returns
        -------
        _ArtistList
            Handle list for the drawn bar series.

        Example
        -------
        >>> fig, ax = plt.subplots()
        >>> ax.bar(["A", "B", "C"], [3.2, 4.8, 2.5], yerr=[0.3, 0.4, 0.2])
        """
        val_arg = height if height is not None else y
        ew = (
            edgewidth
            if edgewidth is not None
            else (linewidth if linewidth is not None else lw)
        )
        eff_fc = facecolor if facecolor is not None else fc
        if eff_fc is not None and (
            color is None
            or (isinstance(color, str) and color.strip().lower() == "none")
        ):
            eff_col = eff_fc
        else:
            eff_col = color if color is not None else eff_fc
        eff_ec = edgecolor if edgecolor is not None else ec
        eff_lbl = labels if labels is not None else label
        eff_hatch = hatch if hatch is not None else hatches
        eff_align = extra_kwargs.pop("align", "center")
        call_colors = self._resolve_call_cycle(cycle, cycle_kw)

        # Statistical bar reduction (mean/median + boxpctiles/boxstd/barstds/barpctiles)
        bar_boxpctiles = extra_kwargs.pop(
            "boxpctiles", extra_kwargs.pop("boxpctile", None)
        )
        bar_boxstds = extra_kwargs.pop("boxstds", extra_kwargs.pop("boxstd", None))
        bar_barstds = extra_kwargs.pop("barstds", extra_kwargs.pop("barstd", None))
        bar_barpctiles = extra_kwargs.pop(
            "barpctiles", extra_kwargs.pop("barpctile", None)
        )
        bar_bars_flag = extra_kwargs.pop("bars", None)
        if bar_bars_flag is False:
            bar_barstds = None
            bar_barpctiles = None
        has_bar_stat = bool(mean or means or median or medians) or any(
            v is not None and v is not False
            for v in (bar_boxpctiles, bar_boxstds, bar_barstds, bar_barpctiles)
        )
        if has_bar_stat and data is None and hue is None and by is None:
            raw_vals = val_arg if val_arg is not None else x
            raw_pos = x if val_arg is not None else None
            arr_s = _to_float_array(raw_vals)
            if arr_s.ndim == 1:
                arr_2d = arr_s.reshape(-1, 1)
            elif arr_s.ndim == 2:
                arr_2d = arr_s
            else:
                arr_2d = arr_s.reshape(arr_s.shape[0], -1)
            n_cols = arr_2d.shape[1]
            pos_s = (
                np.asarray(raw_pos, dtype=np.float64).ravel()
                if raw_pos is not None
                else np.arange(n_cols, dtype=np.float64)
            )
            use_med = bool(median or medians) or (
                not (mean or means)
                and any(
                    v is not None and v is not False
                    for v in (bar_boxpctiles, bar_barpctiles)
                )
            )
            centers = (
                np.nanmedian(arr_2d, axis=0) if use_med else np.nanmean(arr_2d, axis=0)
            )
            bar_w = (
                float(width) if (np.isscalar(width) and float(width) != 0.8) else 0.4
            )
            res = self._bar_impl(
                pos_arg=pos_s,
                val_arg=centers,
                width=bar_w,
                bottom=bottom,
                horizontal=False,
                data=None,
                hue=None,
                by=None,
                color=eff_col,
                edgecolor=eff_ec,
                edgewidth=ew,
                alpha=alpha,
                label=eff_lbl,
                tick_label=tick_label,
                zorder=zorder,
                hatch=eff_hatch,
                stacked=False,
                negpos=bool(negpos),
                negcolor=negcolor,
                poscolor=poscolor,
                call_colors=call_colors,
                absolute_width=True,
                bar_labels=bar_labels,
                bar_labels_kw=bar_labels_kw,
                align=eff_align,
                autoformat=autoformat,
            )
            self._draw_2d_stat_reduction(
                pos_s,
                arr_2d,
                means=bool(mean or means),
                medians=use_med,
                barstds=bar_barstds,
                boxstds=bar_boxstds,
                shadestds=None,
                fadestds=None,
                barpctiles=bar_barpctiles,
                boxpctiles=bar_boxpctiles,
                shadepctiles=None,
                fadepctiles=None,
                color="#000000",
                alpha=1.0,
                zorder=(zorder + 2) if zorder is not None else 4,
            )
            self._maybe_add_guides(
                None,
                colorbar=colorbar,
                colorbar_kw=colorbar_kw,
                legend=legend,
                legend_kw=legend_kw,
            )
            self.containers.append(res)
            return res

        res = self._bar_impl(
            pos_arg=x,
            val_arg=val_arg,
            width=width,
            bottom=bottom,
            horizontal=False,
            data=data,
            hue=hue,
            by=by,
            color=eff_col,
            edgecolor=eff_ec,
            edgewidth=ew,
            alpha=alpha,
            label=eff_lbl,
            tick_label=tick_label,
            zorder=zorder,
            hatch=eff_hatch,
            stacked=bool(stacked or stack),
            negpos=bool(negpos),
            negcolor=negcolor,
            poscolor=poscolor,
            call_colors=call_colors,
            absolute_width=absolute_width,
            bar_labels=bar_labels,
            bar_labels_kw=bar_labels_kw,
            align=eff_align,
            autoformat=autoformat,
        )
        if yerr is not None and hue is None and by is None and data is None:
            self._draw_bar_errorbars(
                x,
                val_arg,
                bottom,
                yerr,
                horizontal=False,
                ecolor=ecolor,
                elinewidth=elinewidth,
            )
        self._maybe_add_guides(
            None,
            colorbar=colorbar,
            colorbar_kw=colorbar_kw,
            legend=legend,
            legend_kw=legend_kw,
        )
        self.containers.append(res)
        return res

    def barh(
        self,
        *args: Any,
        y: Any = None,
        width: Any = None,
        height: Any = None,
        left: Any = None,
        x: Any = None,
        xerr: Any = None,
        ecolor: str = "#22252A",
        elinewidth: float = 1.25,
        data: Any = None,
        hue: Any = None,
        by: Any = None,
        color: Any = None,
        fc: Any = None,
        facecolor: Any = None,
        edgecolor: Any = None,
        ec: Any = None,
        edgewidth: float | None = None,
        linewidth: float | None = None,
        lw: float | None = None,
        alpha: Any = 1.0,
        label: Any = None,
        labels: Any = None,
        tick_label: list[str] | None = None,
        zorder: int | None = None,
        hatch: Any = None,
        hatches: Any = None,
        stacked: bool = False,
        stack: bool = False,
        negpos: bool = False,
        negcolor: str | None = None,
        poscolor: str | None = None,
        absolute_width: bool | None = None,
        bar_labels: Any = None,
        bar_labels_kw: Mapping[str, Any] | None = None,
        autoformat: bool = True,
        mean: bool = False,
        median: bool = False,
        means: bool = False,
        medians: bool = False,
        cycle: Any = None,
        cycle_kw: dict[str, Any] | None = None,
        colorbar: Any = None,
        colorbar_kw: dict[str, Any] | None = None,
        legend: Any = None,
        legend_kw: dict[str, Any] | None = None,
        **extra_kwargs: Any,
    ) -> _ArtistList:
        """Draw horizontal bars with optional dodging, stacking, error bars, and value labels.

        Parameters
        ----------
        *args : array-like or float
            Positional ``(y, width[, height[, left]])`` (Matplotlib style) or
            ``(y, vals)`` combined with scalar ``width=`` for bar thickness (UltraPlot style).
        y : array-like, optional
            Bar y positions or category labels.
        width : array-like or float, optional
            Bar lengths along the x-axis, or scalar bar thickness when ``(y, vals)``
            are passed positionally (UltraPlot compatibility).
        height : float, default 0.8
            Bar thickness along the y-axis.
        xerr : array-like, optional
            Horizontal error bar extents.
        stacked, negpos : bool, default False
            Stack multiple series or color positive/negative bars distinctly.

        Returns
        -------
        _ArtistList
            Handle list for the drawn bar series.

        Example
        -------
        >>> fig, ax = plt.subplots()
        >>> ax.barh(["Ctrl", "Treat"], [1.4, 2.9], xerr=[0.2, 0.3])
        """
        pos_arg = y
        val_arg = x
        bar_height = height
        bar_left = left

        if len(args) == 1:
            if pos_arg is None:
                pos_arg = args[0]
            elif val_arg is None and width is None:
                val_arg = args[0]
            else:
                raise TypeError(
                    "barh() got multiple values for positional argument 'y'"
                )
        elif len(args) == 2:
            if pos_arg is not None:
                raise TypeError(
                    "barh() got multiple values for positional argument 'y'"
                )
            pos_arg, val_arg = args[0], args[1]
            if width is not None:
                if bar_height is None:
                    bar_height = width
                else:
                    raise TypeError("barh() got multiple values for argument 'width'")
        elif len(args) == 3:
            if pos_arg is not None:
                raise TypeError(
                    "barh() got multiple values for positional argument 'y'"
                )
            if bar_height is not None:
                raise TypeError("barh() got multiple values for argument 'height'")
            pos_arg, val_arg, bar_height = args[0], args[1], args[2]
        elif len(args) == 4:
            if pos_arg is not None or bar_height is not None or bar_left is not None:
                raise TypeError("barh() got duplicate positional and keyword arguments")
            pos_arg, val_arg, bar_height, bar_left = args[0], args[1], args[2], args[3]
        elif len(args) > 4:
            raise TypeError(
                f"barh() expected at most 4 positional arguments, got {len(args)}"
            )

        if len(args) < 2 and width is not None:
            if (
                val_arg is not None
                and bar_height is None
                and np.isscalar(width)
                and not isinstance(width, (str, bytes))
            ):
                bar_height = width
            else:
                val_arg = width

        if bar_height is None:
            bar_height = 0.8

        ew = (
            edgewidth
            if edgewidth is not None
            else (linewidth if linewidth is not None else lw)
        )
        eff_fc = facecolor if facecolor is not None else fc
        if eff_fc is not None and (
            color is None
            or (isinstance(color, str) and color.strip().lower() == "none")
        ):
            eff_col = eff_fc
        else:
            eff_col = color if color is not None else eff_fc
        eff_ec = edgecolor if edgecolor is not None else ec
        eff_lbl = labels if labels is not None else label
        eff_hatch = hatch if hatch is not None else hatches
        eff_align = extra_kwargs.pop("align", "center")
        call_colors = self._resolve_call_cycle(cycle, cycle_kw)
        res = self._bar_impl(
            pos_arg=pos_arg,
            val_arg=val_arg,
            width=bar_height,
            bottom=bar_left,
            horizontal=True,
            data=data,
            hue=hue,
            by=by,
            color=eff_col,
            edgecolor=eff_ec,
            edgewidth=ew,
            alpha=alpha,
            label=eff_lbl,
            tick_label=tick_label,
            zorder=zorder,
            hatch=eff_hatch,
            stacked=bool(stacked or stack),
            negpos=bool(negpos),
            negcolor=negcolor,
            poscolor=poscolor,
            call_colors=call_colors,
            absolute_width=absolute_width,
            bar_labels=bar_labels,
            bar_labels_kw=bar_labels_kw,
            align=eff_align,
            autoformat=autoformat,
        )
        if xerr is not None and hue is None and by is None and data is None:
            self._draw_bar_errorbars(
                pos_arg,
                val_arg,
                bar_left,
                xerr,
                horizontal=True,
                ecolor=ecolor,
                elinewidth=elinewidth,
            )
        self._maybe_add_guides(
            None,
            colorbar=colorbar,
            colorbar_kw=colorbar_kw,
            legend=legend,
            legend_kw=legend_kw,
        )
        return res

    def hist(
        self,
        x: Any = None,
        bins: int | None = None,
        range: tuple[float, float] | None = None,
        density: bool = False,
        cumulative: bool = False,
        orientation: str = "vertical",
        *,
        horizontal: bool | None = None,
        data: Any = None,
        hue: Any = None,
        by: Any = None,
        color: Any = None,
        fc: Any = None,
        facecolor: Any = None,
        edgecolor: str | None = None,
        ec: str | None = None,
        alpha: float = 0.85,
        label: Any = None,
        labels: Any = None,
        zorder: int | None = None,
        hatch: str | None = None,
        stacked: bool = False,
        stack: bool | None = None,
        fill: bool = True,
        histtype: str | None = None,
        linewidth: float | None = None,
        lw: float | None = None,
        cycle: Any = None,
        cycle_kw: dict[str, Any] | None = None,
        colorbar: Any = None,
        colorbar_kw: dict[str, Any] | None = None,
        legend: Any = None,
        legend_kw: dict[str, Any] | None = None,
        **extra_kwargs: Any,
    ) -> Axes:
        """Draw a 1D histogram with optional density normalization, stacking, and grouping.

        Parameters
        ----------
        x : array-like or sequence of arrays
            Sample values (or column name when ``data=`` is supplied).
        bins : int, optional
            Number of equal-width bins (auto-selected when omitted).
        density : bool, default False
            Normalize counts into a probability density integrating to 1.
        cumulative : bool, default False
            Plot cumulative counts/density.
        stacked, fill : bool, optional
            Stack multi-series histograms or draw outline-only steps (``fill=False``).

        Returns
        -------
        Axes
            This axes for chaining.

        Example
        -------
        >>> fig, ax = plt.subplots()
        >>> ax.hist(samples, bins=30, density=True, alpha=0.8)
        """
        import builtins as _builtins

        if label is None and labels is not None:
            label = labels
        if color is None:
            color = facecolor if facecolor is not None else fc

        eff_ht = str(histtype).strip().lower() if histtype is not None else None
        eff_stacked = (bool(stack) if stack is not None else bool(stacked)) or (
            eff_ht == "barstacked"
        )
        eff_ec = edgecolor if edgecolor is not None else ec
        eff_alpha = 0.85 if alpha is None else float(alpha)
        rust_bins: int | None = None
        if isinstance(bins, (int, np.integer)):
            bins_arg: Any = int(bins)
            rust_bins = int(bins)
        elif bins is None:
            bins_arg = 10
            rust_bins = None
        elif isinstance(bins, (list, tuple, np.ndarray)):
            b_arr = np.asarray(bins, dtype=np.float64).ravel()
            bins_arg = b_arr
            if b_arr.size >= 2:
                rust_bins = int(b_arr.size - 1)
                if range is None:
                    range = (float(b_arr[0]), float(b_arr[-1]))
        else:
            bins_arg = bins
            rust_bins = None
        is_horiz = (
            bool(horizontal)
            if horizontal is not None
            else str(orientation).strip().lower().startswith("h")
        )
        call_colors = self._resolve_call_cycle(cycle, cycle_kw)

        def _emit_step_hist(
            series_list: list[np.ndarray], series_labels: list[str | None]
        ) -> None:
            finite_parts = [v[np.isfinite(v)] for v in series_list if v.size > 0]
            if not finite_parts:
                return
            all_vals = np.concatenate(finite_parts)
            edges = np.histogram_bin_edges(all_vals, bins=bins_arg, range=range)
            bin_w = float(np.mean(np.diff(edges))) if edges.size >= 2 else 1.0
            total_area = (
                float(all_vals.size) * bin_w
                if density and all_vals.size > 0 and bin_w > 0.0
                else 1.0
            )
            default_cycle = Cycle(rc["cycle"])
            for idx, (v_arr, lbl) in enumerate(zip(series_list, series_labels)):
                counts, _ = np.histogram(v_arr[np.isfinite(v_arr)], bins=edges)
                vals_f = counts.astype(np.float64)
                if cumulative:
                    vals_f = np.cumsum(vals_f)
                if density and total_area > 0.0:
                    vals_f = vals_f / total_area
                s_col = (
                    eff_ec
                    if eff_ec is not None
                    else (
                        color
                        if color is not None
                        else (
                            call_colors[idx % len(call_colors)]
                            if call_colors
                            else default_cycle.color_at(idx)
                        )
                    )
                )
                self.stairs(
                    vals_f,
                    edges,
                    orientation="horizontal" if is_horiz else "vertical",
                    baseline=0.0,
                    fill=False,
                    color=s_col,
                    linewidth=1.1,
                    alpha=eff_alpha,
                    label=lbl,
                    zorder=zorder,
                )

        def _emit_stacked_hist(
            series_list: list[np.ndarray], series_labels: list[str | None]
        ) -> None:
            finite_parts = [v[np.isfinite(v)] for v in series_list if v.size > 0]
            if not finite_parts:
                return
            all_vals = np.concatenate(finite_parts)
            edges = np.histogram_bin_edges(all_vals, bins=bins_arg, range=range)
            centers = 0.5 * (edges[:-1] + edges[1:])
            bin_w = float(np.mean(np.diff(edges))) if edges.size >= 2 else 1.0
            total_area = (
                float(all_vals.size) * bin_w
                if density and all_vals.size > 0 and bin_w > 0.0
                else 1.0
            )
            cum_bottom = np.zeros(centers.size, dtype=np.float64)
            for idx, (v_arr, lbl) in enumerate(zip(series_list, series_labels)):
                counts, _ = np.histogram(v_arr[np.isfinite(v_arr)], bins=edges)
                vals_f = counts.astype(np.float64)
                if cumulative:
                    vals_f = np.cumsum(vals_f)
                if density and total_area > 0.0:
                    vals_f = vals_f / total_area
                s_col = (
                    color
                    if color is not None
                    else (call_colors[idx % len(call_colors)] if call_colors else None)
                )
                self._handle.add_bar(
                    self._id,
                    centers,
                    vals_f,
                    width=bin_w,
                    bottoms=cum_bottom.copy(),
                    horizontal=is_horiz,
                    color=s_col,
                    edgecolor=eff_ec,
                    edgewidth=None,
                    alpha=eff_alpha,
                    label=lbl,
                    category_labels=None,
                    zorder=zorder,
                    hatch=hatch,
                )
                cum_bottom = cum_bottom + vals_f

        def _emit_multi_bar_hist(
            series_list: list[np.ndarray],
            series_labels: list[str | None],
            *,
            dodged: bool,
        ) -> None:
            finite_parts = [v[np.isfinite(v)] for v in series_list if v.size > 0]
            if not finite_parts:
                return
            all_vals = np.concatenate(finite_parts)
            edges = np.histogram_bin_edges(all_vals, bins=bins_arg, range=range)
            centers = 0.5 * (edges[:-1] + edges[1:])
            bin_w = float(np.mean(np.diff(edges))) if edges.size >= 2 else 1.0
            if dodged:
                offsets, bar_w = compute_dodged_offsets(len(series_list), bin_w * 0.85)
            else:
                offsets = [0.0] * len(series_list)
                bar_w = bin_w
            for idx, (v_arr, lbl) in enumerate(zip(series_list, series_labels)):
                v_fin = v_arr[np.isfinite(v_arr)]
                counts, _ = np.histogram(v_fin, bins=edges)
                vals_f = counts.astype(np.float64)
                if cumulative:
                    vals_f = np.cumsum(vals_f)
                if density and v_fin.size > 0 and bin_w > 0.0:
                    vals_f = vals_f / (float(v_fin.size) * bin_w)
                s_col = (
                    color
                    if color is not None
                    else (call_colors[idx % len(call_colors)] if call_colors else None)
                )
                self._handle.add_bar(
                    self._id,
                    centers + offsets[idx],
                    vals_f,
                    width=bar_w,
                    bottoms=None,
                    horizontal=is_horiz,
                    color=s_col,
                    edgecolor=eff_ec,
                    edgewidth=None,
                    alpha=eff_alpha,
                    label=lbl,
                    category_labels=None,
                    zorder=zorder,
                    hatch=hatch,
                )

        if hue is not None or by is not None:
            groups = extract_grouped_hue(data=data, x=x, hue=hue, by=by)
            if eff_stacked:
                s_list: list[np.ndarray] = []
                s_lbls: list[str | None] = []
                for hue_label, grp in groups:
                    vals = grp["x"]
                    if vals is None:
                        raise ValueError("hist() requires values")
                    v_num, _, _ = to_numeric_or_categorical(vals)
                    s_list.append(np.asarray(v_num, dtype=np.float64))
                    s_lbls.append(
                        str(hue_label)
                        if hue_label is not None
                        else (
                            label
                            if isinstance(label, str) or label is None
                            else str(label)
                        )
                    )
                _emit_stacked_hist(s_list, s_lbls)
            else:
                for idx, (hue_label, grp) in enumerate(groups):
                    vals = grp["x"]
                    if vals is None:
                        raise ValueError("hist() requires values")
                    v_num, _, _ = to_numeric_or_categorical(vals)
                    s_col = (
                        color
                        if color is not None
                        else (
                            call_colors[idx % len(call_colors)] if call_colors else None
                        )
                    )
                    self._handle.add_histogram(
                        self._id,
                        v_num,
                        bins=rust_bins,
                        range=range,
                        density=bool(density),
                        cumulative=bool(cumulative),
                        horizontal=is_horiz,
                        color=s_col,
                        edgecolor=eff_ec,
                        alpha=eff_alpha,
                        label=str(hue_label)
                        if hue_label is not None
                        else (
                            label
                            if isinstance(label, str) or label is None
                            else str(label)
                        ),
                        zorder=zorder,
                        hatch=hatch,
                    )
            self._maybe_add_guides(
                None,
                colorbar=colorbar,
                colorbar_kw=colorbar_kw,
                legend=legend,
                legend_kw=legend_kw,
            )
            return self

        if data is None and is_sequence_of_sequences(x):
            seq = (
                list(x)
                if not isinstance(x, np.ndarray)
                else [x[:, i] for i in _builtins.range(x.shape[1])]
            )
            labels_seq = (
                [str(l) if l is not None else None for l in label]
                if isinstance(label, (list, tuple))
                else [label if isinstance(label, str) or label is None else str(label)]
                * len(seq)
            )
            s_list = [
                np.asarray(to_numeric_or_categorical(arr)[0], dtype=np.float64)
                for arr in seq
            ]
            if not fill or eff_ht == "step":
                _emit_step_hist(s_list, labels_seq)
            elif eff_stacked:
                _emit_stacked_hist(s_list, labels_seq)
            else:
                use_dodged = (eff_ht == "bar") or (eff_ht is None and eff_alpha >= 0.8)
                _emit_multi_bar_hist(s_list, labels_seq, dodged=use_dodged)
            self._maybe_add_guides(
                None,
                colorbar=colorbar,
                colorbar_kw=colorbar_kw,
                legend=legend,
                legend_kw=legend_kw,
            )
            return self

        vals = extract_1d_values(data=data, key_or_values=x)
        v_num, _, _ = to_numeric_or_categorical(vals)
        if not fill:
            _emit_step_hist(
                [np.asarray(v_num, dtype=np.float64)],
                [label if isinstance(label, str) or label is None else str(label)],
            )
            self._maybe_add_guides(
                None,
                colorbar=colorbar,
                colorbar_kw=colorbar_kw,
                legend=legend,
                legend_kw=legend_kw,
            )
            return self
        use_col = (
            color if color is not None else (call_colors[0] if call_colors else None)
        )
        self._handle.add_histogram(
            self._id,
            v_num,
            bins=rust_bins,
            range=range,
            density=bool(density),
            cumulative=bool(cumulative),
            horizontal=is_horiz,
            color=use_col,
            edgecolor=eff_ec,
            alpha=eff_alpha,
            label=label if isinstance(label, str) or label is None else str(label),
            zorder=zorder,
            hatch=hatch,
        )
        self._maybe_add_guides(
            None,
            colorbar=colorbar,
            colorbar_kw=colorbar_kw,
            legend=legend,
            legend_kw=legend_kw,
        )
        return self

    def histh(self, x: Any = None, bins: Any = None, **kwargs: Any) -> Axes:
        """Draw a horizontal histogram."""
        kwargs.pop("orientation", None)
        kwargs.pop("horizontal", None)
        if bins is not None and "bins" not in kwargs:
            kwargs["bins"] = bins
        return self.hist(x, orientation="horizontal", **kwargs)

    def _dist_plot_impl(
        self,
        kind: str,
        dataset: Any,
        positions: Any,
        width: float,
        horizontal: bool,
        data: Any,
        x: Any,
        y: Any,
        hue: Any,
        by: Any,
        color: str | None,
        edgecolor: str | None,
        alpha: float,
        label: str | None,
        labels: list[str] | None,
        zorder: int | None,
        extra_kwargs: dict[str, Any],
        call_colors: list[str] | None = None,
    ) -> Axes:
        add_fn = (
            self._handle.add_boxplot if kind == "box" else self._handle.add_violinplot
        )
        cycle_items = bool(extra_kwargs.get("_cycle_items", False))
        auto_width = bool(extra_kwargs.get("_auto_width", False))
        clean_extra = {k: v for k, v in extra_kwargs.items() if not k.startswith("_")}
        grouped_only_split = clean_extra.pop("split", False)
        has_hue = (hue is not None) or (by is not None)

        if data is not None or has_hue:
            val_col = y if y is not None else dataset
            cat_col = x
            if cat_col is not None and has_hue:
                groups = extract_grouped_hue(
                    data=data, x=cat_col, y=val_col, hue=hue, by=by
                )
                raw_x, _ = extract_xy(data=data, x=cat_col, y=val_col)
                if raw_x is None:
                    raise ValueError("x categories required when grouping with hue")
                _, ordered_cats = encode_categories_with_order(raw_x)
                base_positions = [float(i + 1) for i in range(len(ordered_cats))]

                native_grouped = getattr(
                    self._handle,
                    "add_grouped_boxplot" if kind == "box" else "add_grouped_violin",
                    None,
                )
                if native_grouped is not None:
                    hue_labels_list: list[str] = []
                    hue_matrix: list[list[np.ndarray]] = []
                    hue_colors: list[str] | None = None
                    if isinstance(color, (list, tuple)) and len(color) > 0:
                        hue_colors = [str(c) for c in color]
                    elif color is not None:
                        hue_colors = [str(color)]
                    elif call_colors:
                        hue_colors = [str(c) for c in call_colors]

                    for hue_label, grp in groups:
                        gx = grp["x"]
                        gy = grp["y"]
                        if gx is None or gy is None:
                            continue
                        gx_str = [str(v) for v in gx.tolist()]
                        row_cells: list[np.ndarray] = []
                        for cat_name in ordered_cats:
                            mask = np.array([v == cat_name for v in gx_str], dtype=bool)
                            vals = gy[mask]
                            if vals.size > 0:
                                v_num, _, _ = to_numeric_or_categorical(vals)
                                row_cells.append(v_num)
                            else:
                                row_cells.append(np.empty(0, dtype=np.float64))
                        hue_labels_list.append(
                            str(hue_label)
                            if hue_label is not None
                            else (str(label) if label is not None else "")
                        )
                        hue_matrix.append(row_cells)

                    grouped_extra = dict(clean_extra)
                    if kind == "violin":
                        grouped_extra["split"] = bool(grouped_only_split)
                    if "hatch" in grouped_extra:
                        grouped_extra["hatch"] = _normalize_hatch(
                            grouped_extra["hatch"]
                        )
                    native_grouped(
                        self._id,
                        ordered_cats,
                        hue_labels_list,
                        hue_matrix,
                        group_width=float(width),
                        horizontal=horizontal,
                        alpha=float(alpha),
                        category_centers=base_positions,
                        colors=hue_colors,
                        edgecolor=edgecolor,
                        zorder=zorder,
                        **grouped_extra,
                    )
                    return self

                offsets, dodged_w = compute_dodged_offsets(len(groups), float(width))

                for h_idx, (hue_label, grp) in enumerate(groups):
                    gx = grp["x"]
                    gy = grp["y"]
                    if gx is None or gy is None:
                        continue
                    gx_str = [str(v) for v in gx.tolist()]
                    sub_groups: list[np.ndarray] = []
                    sub_pos: list[float] = []
                    for c_idx, cat_name in enumerate(ordered_cats):
                        mask = np.array([v == cat_name for v in gx_str], dtype=bool)
                        vals = gy[mask]
                        if vals.size > 0:
                            v_num, _, _ = to_numeric_or_categorical(vals)
                            sub_groups.append(v_num)
                            sub_pos.append(base_positions[c_idx] + offsets[h_idx])
                    if sub_groups:
                        grp_col = (
                            color[h_idx % len(color)]
                            if isinstance(color, (list, tuple))
                            else (
                                color
                                if color is not None
                                else (
                                    call_colors[h_idx % len(call_colors)]
                                    if call_colors
                                    else None
                                )
                            )
                        )
                        add_fn(
                            self._id,
                            sub_groups,
                            positions=sub_pos,
                            width=dodged_w,
                            horizontal=horizontal,
                            color=grp_col,
                            edgecolor=edgecolor,
                            alpha=float(alpha),
                            label=str(hue_label) if hue_label is not None else label,
                            zorder=zorder,
                            **clean_extra,
                        )
                if horizontal:
                    self._handle.format_axes(
                        self._id, yticks=base_positions, yticklabels=ordered_cats
                    )
                else:
                    self._handle.format_axes(
                        self._id, xticks=base_positions, xticklabels=ordered_cats
                    )
                return self

            if has_hue:
                groups = extract_grouped_hue(data=data, x=val_col, hue=hue, by=by)
                grp_arrays = []
                grp_labels = []
                for hue_label, grp in groups:
                    if grp["x"] is not None:
                        v_num, _, _ = to_numeric_or_categorical(grp["x"])
                        grp_arrays.append(v_num)
                        grp_labels.append(str(hue_label))
                pos = (
                    positions
                    if positions is not None
                    else [float(i) for i in range(len(grp_arrays))]
                )
                if (call_colors or len(grp_arrays) > 1) and color is None:
                    for idx, (arr, p_i, glbl) in enumerate(
                        zip(grp_arrays, pos, grp_labels)
                    ):
                        add_fn(
                            self._id,
                            [arr],
                            positions=[p_i],
                            width=float(width),
                            horizontal=horizontal,
                            color=call_colors[idx % len(call_colors)]
                            if call_colors
                            else None,
                            edgecolor=edgecolor,
                            alpha=float(alpha),
                            label=glbl,
                            zorder=zorder,
                            **clean_extra,
                        )
                else:
                    add_fn(
                        self._id,
                        grp_arrays,
                        positions=pos,
                        width=float(width),
                        horizontal=horizontal,
                        color=color if not isinstance(color, (list, tuple)) else None,
                        edgecolor=edgecolor,
                        alpha=float(alpha),
                        label=label,
                        labels=grp_labels,
                        zorder=zorder,
                        **clean_extra,
                    )
                if horizontal:
                    self._handle.format_axes(
                        self._id, yticks=pos, yticklabels=grp_labels
                    )
                else:
                    self._handle.format_axes(
                        self._id, xticks=pos, xticklabels=grp_labels
                    )
                return self

            if cat_col is not None and val_col is not None:
                groups = extract_grouped_hue(data=data, x=val_col, hue=cat_col)
                grp_arrays = []
                grp_labels = []
                for cat_label, grp in groups:
                    if grp["x"] is not None:
                        v_num, _, _ = to_numeric_or_categorical(grp["x"])
                        grp_arrays.append(v_num)
                        grp_labels.append(str(cat_label))
                pos = (
                    positions
                    if positions is not None
                    else [float(i) for i in range(len(grp_arrays))]
                )
                if (call_colors or (kind == "violin" or cycle_items)) and color is None:
                    for idx, (arr, p_i, glbl) in enumerate(
                        zip(grp_arrays, pos, grp_labels)
                    ):
                        add_fn(
                            self._id,
                            [arr],
                            positions=[p_i],
                            width=float(width),
                            horizontal=horizontal,
                            color=call_colors[idx % len(call_colors)]
                            if call_colors
                            else None,
                            edgecolor=edgecolor,
                            alpha=float(alpha),
                            label=glbl,
                            zorder=zorder,
                            **clean_extra,
                        )
                else:
                    add_fn(
                        self._id,
                        grp_arrays,
                        positions=pos,
                        width=float(width),
                        horizontal=horizontal,
                        color=color if not isinstance(color, (list, tuple)) else None,
                        edgecolor=edgecolor,
                        alpha=float(alpha),
                        label=label,
                        labels=grp_labels,
                        zorder=zorder,
                        **clean_extra,
                    )
                if horizontal:
                    self._handle.format_axes(
                        self._id, yticks=pos, yticklabels=grp_labels
                    )
                else:
                    self._handle.format_axes(
                        self._id, xticks=pos, xticklabels=grp_labels
                    )
                return self

        # Direct arrays / sequence of arrays
        if dataset is None:
            raise ValueError("dataset or data= must be provided")
        if hasattr(dataset, "columns") and hasattr(dataset, "to_numpy"):
            if labels is None:
                labels = [str(c) for c in dataset.columns]
            raw_groups = [
                _to_float_array(dataset[c].to_numpy()).ravel() for c in dataset.columns
            ]
        elif isinstance(dataset, np.ndarray) and dataset.ndim == 2:
            ds_f = _to_float_array(dataset)
            raw_groups = [ds_f[:, i].ravel() for i in range(ds_f.shape[1])]
        elif isinstance(dataset, np.ndarray) and dataset.dtype == object:
            raw_groups = [_to_float_array(g).ravel() for g in dataset]
        elif is_sequence_of_sequences(dataset):
            raw_groups = [_to_float_array(g).ravel() for g in dataset]
        else:
            raw_groups = [_to_float_array(dataset).ravel()]

        pos_list = (
            [float(p) for p in positions]
            if positions is not None
            else [float(i) for i in range(len(raw_groups))]
        )
        eff_dist_w = float(width)
        if len(pos_list) >= 2 and auto_width:
            pos_diffs = np.diff(np.sort(np.asarray(pos_list, dtype=np.float64)))
            pos_diffs = pos_diffs[pos_diffs > 1e-12]
            if pos_diffs.size > 0:
                eff_dist_w = min(eff_dist_w, 0.45 * float(np.min(pos_diffs)))
        per_item_colors: list[str] | None = None
        cycle_each_item = False
        if isinstance(color, (list, tuple)):
            per_item_colors = [str(c) for c in color]
        elif call_colors and color is None:
            per_item_colors = list(call_colors)
        elif (
            color is None and len(raw_groups) > 1 and (kind == "violin" or cycle_items)
        ):
            cycle_each_item = True

        vec_alphas = alpha if isinstance(alpha, (list, tuple, np.ndarray)) else None
        raw_hatch = clean_extra.get("hatch")
        vec_hatches = (
            raw_hatch if isinstance(raw_hatch, (list, tuple, np.ndarray)) else None
        )
        if vec_hatches is not None:
            clean_extra = {k: v for k, v in clean_extra.items() if k != "hatch"}
        dist_handles: list[_ArtistHandle] = []

        if (
            per_item_colors is not None
            or cycle_each_item
            or vec_alphas is not None
            or vec_hatches is not None
        ):
            for idx, (arr, p_i) in enumerate(zip(raw_groups, pos_list)):
                glbl = (
                    labels[idx]
                    if (labels and idx < len(labels))
                    else (label if idx == 0 else None)
                )
                item_col = (
                    per_item_colors[idx % len(per_item_colors)]
                    if per_item_colors is not None
                    else (color if isinstance(color, str) else None)
                )
                item_alpha = (
                    float(vec_alphas[idx % len(vec_alphas)])
                    if vec_alphas is not None
                    else float(alpha)
                )
                item_extra = dict(clean_extra)
                if vec_hatches is not None and kind == "box":
                    item_extra["hatch"] = _normalize_hatch(
                        vec_hatches[idx % len(vec_hatches)]
                    )
                elif "hatch" in item_extra:
                    item_extra["hatch"] = _normalize_hatch(item_extra["hatch"])
                add_fn(
                    self._id,
                    [arr],
                    positions=[p_i],
                    width=eff_dist_w,
                    horizontal=horizontal,
                    color=item_col,
                    edgecolor=edgecolor,
                    alpha=item_alpha,
                    label=glbl,
                    zorder=zorder,
                    **item_extra,
                )
                dist_handles.append(
                    _ArtistHandle(
                        self, kind="patch", label=glbl, color=item_col, alpha=item_alpha
                    )
                )
        else:
            add_fn(
                self._id,
                raw_groups,
                positions=pos_list,
                width=eff_dist_w,
                horizontal=horizontal,
                color=color,
                edgecolor=edgecolor,
                alpha=float(alpha),
                label=label,
                labels=labels,
                zorder=zorder,
                **clean_extra,
            )
            for idx in range(len(raw_groups)):
                glbl = (
                    labels[idx]
                    if (labels and idx < len(labels))
                    else (label if idx == 0 else None)
                )
                dist_handles.append(
                    _ArtistHandle(
                        self, kind="patch", label=glbl, color=color, alpha=float(alpha)
                    )
                )
        if labels:
            if horizontal:
                self._handle.format_axes(
                    self._id, yticks=pos_list, yticklabels=list(labels)
                )
            else:
                self._handle.format_axes(
                    self._id, xticks=pos_list, xticklabels=list(labels)
                )
        elif pos_list:
            if horizontal:
                self._handle.format_axes(self._id, yticks=pos_list)
            else:
                self._handle.format_axes(self._id, xticks=pos_list)
        return _ArtistList(self, dist_handles)

    def boxplot(
        self,
        x: Any = None,
        positions: Any = None,
        widths: float | None = None,
        vert: bool = True,
        *,
        width: float | None = None,
        horizontal: bool | None = None,
        showfliers: bool = True,
        show_fliers: bool | None = None,
        showmeans: bool = False,
        show_means: bool | None = None,
        means: bool = False,
        mean: bool = False,
        medians: bool = False,
        median: bool = False,
        fill: bool | None = None,
        fillalpha: Any = None,
        data: Any = None,
        y: Any = None,
        hue: Any = None,
        by: Any = None,
        color: Any = None,
        fillcolor: Any = None,
        facecolor: Any = None,
        fc: Any = None,
        edgecolor: str | None = None,
        alpha: Any = 0.8,
        label: str | None = None,
        labels: list[str] | None = None,
        zorder: int | None = None,
        hatch: Any = None,
        hatches: Any = None,
        lw: float | None = None,
        linewidth: float | None = None,
        boxlw: Any = None,
        notch: bool = False,
        whis: Any = None,
        barstds: Any = None,
        boxstds: Any = None,
        shadestds: Any = None,
        whiskerprops: Mapping[str, Any] | None = None,
        boxprops: Mapping[str, Any] | None = None,
        medianprops: Mapping[str, Any] | None = None,
        meanprops: Mapping[str, Any] | None = None,
        cycle: Any = None,
        cycle_kw: dict[str, Any] | None = None,
        **extra_kwargs: Any,
    ) -> _ArtistList:
        """Draw a box-and-whisker plot with quartile boxes, whiskers, and optional outliers.

        Parameters
        ----------
        x : array-like or sequence of 1D arrays
            Distribution samples (or column name when ``data=`` is supplied).
        positions : sequence of float, optional
            Box center coordinates along the category axis.
        vert : bool, default True
            Draw vertical boxes when ``True`` or horizontal when ``False``.
        showfliers, showmeans : bool, optional
            Toggle outlier points and mean markers.
        data, hue, by : Any, optional
            Optional DataFrame container and dodged grouping variable.

        Returns
        -------
        _ArtistList
            Handle list for the drawn box plot series.

        Example
        -------
        >>> fig, ax = plt.subplots()
        >>> ax.boxplot([g1, g2, g3], labels=["A", "B", "C"])
        """
        # Detect UltraPlot (coords, datas) positional order
        if (
            data is None
            and y is None
            and x is not None
            and positions is not None
            and (
                (
                    isinstance(positions, np.ndarray)
                    and (positions.dtype == object or positions.ndim == 2)
                )
                or is_sequence_of_sequences(positions)
            )
        ):
            x, positions = positions, x

        w = width if width is not None else (widths if widths is not None else 0.5)
        horiz = bool(horizontal) if horizontal is not None else (not bool(vert))
        sf = show_fliers if show_fliers is not None else showfliers
        sm = bool(
            show_means if show_means is not None else (showmeans or means or mean)
        )
        call_colors = self._resolve_call_cycle(cycle, cycle_kw)
        eff_hatch = hatch if hatch is not None else hatches
        eff_color = (
            color
            if color is not None
            else (
                fillcolor
                if fillcolor is not None
                else (facecolor if facecolor is not None else fc)
            )
        )
        eff_fill = (
            bool(fill)
            if fill is not None
            else (
                eff_color is not None
                or call_colors is not None
                or hue is not None
                or by is not None
            )
        )
        if not eff_fill and eff_color is None:
            eff_color = "#FFFFFF"
            eff_alpha: Any = 1.0
        else:
            eff_alpha = fillalpha if fillalpha is not None else alpha

        if y is not None:
            dataset = None
            x_col = x
            y_col = y
        elif data is not None and isinstance(x, str):
            dataset = None
            x_col = None
            y_col = x
        else:
            dataset = x if data is None else None
            x_col = None
            y_col = None

        return self._dist_plot_impl(
            kind="box",
            dataset=dataset,
            positions=positions,
            width=w,
            horizontal=horiz,
            data=data,
            x=x_col,
            y=y_col,
            hue=hue,
            by=by,
            color=eff_color,
            edgecolor=edgecolor,
            alpha=eff_alpha,
            label=label,
            labels=labels,
            zorder=zorder,
            extra_kwargs={
                "show_fliers": bool(sf),
                "show_means": bool(sm),
                "hatch": eff_hatch,
                "_cycle_items": bool(eff_fill),
                "_auto_width": (width is None and widths is None),
            },
            call_colors=call_colors,
        )

    box = boxplot

    def boxh(self, data: Any = None, *args: Any, **kwargs: Any) -> _ArtistList:
        """Draw a horizontal box-and-whisker plot."""
        kwargs.pop("vert", None)
        kwargs.pop("horizontal", None)
        if "x" in kwargs or "y" in kwargs:
            return self.boxplot(*args, data=data, vert=False, **kwargs)
        return self.boxplot(data, *args, vert=False, **kwargs)

    boxploth = boxh

    def violinplot(
        self,
        dataset: Any = None,
        positions: Any = None,
        widths: float | None = None,
        vert: bool = True,
        *,
        width: float | None = None,
        horizontal: bool | None = None,
        side: ViolinSide = "both",
        split: bool = False,
        showmedians: bool = True,
        show_median: bool | None = None,
        show_box: bool = True,
        means: bool = False,
        mean: bool = False,
        medians: bool | None = None,
        median: bool | None = None,
        barstds: Any = None,
        boxstds: Any = None,
        shadestds: Any = None,
        whiskerprops: Mapping[str, Any] | None = None,
        boxprops: Mapping[str, Any] | None = None,
        medianprops: Mapping[str, Any] | None = None,
        meanprops: Mapping[str, Any] | None = None,
        hatch: Any = None,
        hatches: Any = None,
        fillalpha: Any = None,
        lw: float | None = None,
        linewidth: float | None = None,
        data: Any = None,
        x: Any = None,
        y: Any = None,
        hue: Any = None,
        by: Any = None,
        color: Any = None,
        fillcolor: Any = None,
        facecolor: Any = None,
        fc: Any = None,
        edgecolor: str | None = None,
        alpha: Any = 0.75,
        label: str | None = None,
        labels: list[str] | None = None,
        zorder: int | None = None,
        cycle: Any = None,
        cycle_kw: dict[str, Any] | None = None,
        **extra_kwargs: Unpack[ViolinPlotExtraKwargs],
    ) -> _ArtistList:
        """Draw a KDE violin plot with optional half/split violins and inner quartile boxes.

        Parameters
        ----------
        dataset : array-like or sequence of 1D arrays
            Distribution samples (or column name when ``data=`` is supplied).
        positions : sequence of float, optional
            Violin center coordinates along the category axis.
        side : {"both", "low", "high"}, default "both"
            Draw symmetric violins or half-violins on one side.
        split : bool, default False
            Combine two ``hue`` levels into opposing halves of each violin.
        showmedians, show_box : bool, default True
            Display median marker and compact inner IQR box.

        Returns
        -------
        _ArtistList
            Handle list for the drawn violin series.

        Example
        -------
        >>> fig, ax = plt.subplots()
        >>> ax.violinplot([g1, g2], side="both", showmedians=True)
        """
        if (
            data is None
            and y is None
            and dataset is not None
            and positions is not None
            and (
                (
                    isinstance(positions, np.ndarray)
                    and (positions.dtype == object or positions.ndim == 2)
                )
                or is_sequence_of_sequences(positions)
            )
        ):
            dataset, positions = positions, dataset

        w = width if width is not None else (widths if widths is not None else 0.7)
        horiz = bool(horizontal) if horizontal is not None else (not bool(vert))
        if medians is not None:
            smed = bool(medians)
        elif median is not None:
            smed = bool(median)
        elif show_median is not None:
            smed = bool(show_median)
        else:
            smed = bool(showmedians)
        call_colors = self._resolve_call_cycle(cycle, cycle_kw)
        eff_color = (
            color
            if color is not None
            else (
                fillcolor
                if fillcolor is not None
                else (facecolor if facecolor is not None else fc)
            )
        )
        eff_alpha = fillalpha if fillalpha is not None else alpha

        return self._dist_plot_impl(
            kind="violin",
            dataset=dataset,
            positions=positions,
            width=w,
            horizontal=horiz,
            data=data,
            x=x,
            y=y,
            hue=hue,
            by=by,
            color=eff_color,
            edgecolor=edgecolor,
            alpha=eff_alpha,
            label=label,
            labels=labels,
            zorder=zorder,
            extra_kwargs={
                "show_box": bool(show_box),
                "show_median": bool(smed),
                "side": str(side),
                "split": bool(split),
                "_auto_width": (width is None and widths is None),
            },
            call_colors=call_colors,
        )

    violin = violinplot

    def violinh(self, data: Any = None, *args: Any, **kwargs: Any) -> _ArtistList:
        """Draw a horizontal KDE violin plot."""
        kwargs.pop("vert", None)
        kwargs.pop("horizontal", None)
        if "x" in kwargs or "y" in kwargs:
            return self.violinplot(*args, data=data, vert=False, **kwargs)
        return self.violinplot(data, *args, vert=False, **kwargs)

    violinploth = violinh

    def fill_between(
        self,
        x: Any = None,
        y1: Any = None,
        y2: Any = 0.0,
        *,
        where: Any = None,
        interpolate: bool = False,
        negpos: bool = False,
        negcolor: str | None = None,
        poscolor: str | None = None,
        stack: bool = False,
        stacked: bool = False,
        data: Any = None,
        hue: Any = None,
        by: Any = None,
        color: Any = None,
        colors: Any = None,
        facecolor: Any = None,
        fc: Any = None,
        alpha: float | None = 0.35,
        edgecolor: str | None = None,
        edgewidth: float | None = None,
        linewidth: float | None = None,
        lw: float | None = None,
        step: str | None = None,
        label: Any = None,
        labels: Sequence[str] | None = None,
        cycle: Any = None,
        cycle_kw: dict[str, Any] | None = None,
        zorder: int | None = None,
        hatch: str | None = None,
        colorbar: Any = None,
        colorbar_kw: dict[str, Any] | None = None,
        legend: Any = None,
        legend_kw: dict[str, Any] | None = None,
    ) -> Axes:
        """Fill the shaded area between two curves ``(x, y1)`` and ``(x, y2)``.

        Parameters
        ----------
        x : array-like
            Shared x coordinates.
        y1, y2 : array-like or float
            Upper and lower y bounds (``y2`` defaults to ``0.0``).
        where : array-like of bool, optional
            Boolean mask restricting which intervals are shaded.
        negpos, stack : bool, default False
            Color regions by sign (``y1 >= y2`` vs ``y1 < y2``) or stack 2D columns.
        alpha : float, default 0.35
            Fill opacity.

        Returns
        -------
        Axes
            This axes for chaining.

        Example
        -------
        >>> fig, ax = plt.subplots()
        >>> ax.fill_between(x, y - err, y + err, alpha=0.25, label="95% CI")
        """
        # Support positional DataFrame/Dataset as first arg when hue/by or column names are used
        if (
            data is None
            and x is not None
            and (hue is not None or by is not None)
            and hasattr(x, "columns")
            and (hasattr(x, "iloc") or hasattr(x, "get_column"))
        ):
            data = x
            x = None

        if hue is not None or by is not None:
            hue_key = hue if hue is not None else by
            gx_all, gy1_all = extract_xy(data=data, x=x, y=y1)
            if isinstance(y2, str) and data is not None:
                _, gy2_all = extract_xy(data=data, x=x, y=y2)
            elif np.isscalar(y2):
                gy2_all = None
            else:
                gy2_all = np.asarray(y2, dtype=np.float64).ravel()
            hue_arr = extract_1d_values(data=data, key_or_values=hue_key)
            hue_list = hue_arr.tolist()
            levels_h = list(dict.fromkeys(hue_list))
            call_cols = self._resolve_call_cycle(cycle, cycle_kw)
            for idx, lvl in enumerate(levels_h):
                mask = np.array([v == lvl for v in hue_list], dtype=bool)
                sub_x = (
                    gx_all[mask]
                    if gx_all is not None
                    else np.arange(int(mask.sum()), dtype=np.float64)
                )
                sub_y1 = (
                    gy1_all[mask]
                    if gy1_all is not None
                    else np.zeros(int(mask.sum()), dtype=np.float64)
                )
                sub_y2: Any = gy2_all[mask] if gy2_all is not None else y2
                grp_col = (
                    color
                    if color is not None
                    else (call_cols[idx % len(call_cols)] if call_cols else None)
                )
                self.fill_between(
                    sub_x,
                    sub_y1,
                    sub_y2,
                    where=where,
                    interpolate=interpolate,
                    negpos=negpos,
                    negcolor=negcolor,
                    poscolor=poscolor,
                    color=grp_col,
                    facecolor=facecolor,
                    fc=fc,
                    alpha=alpha,
                    edgecolor=edgecolor,
                    edgewidth=edgewidth,
                    linewidth=linewidth,
                    label=str(lvl),
                    zorder=zorder,
                    hatch=hatch,
                )
            self._maybe_add_guides(
                None,
                colorbar=colorbar,
                colorbar_kw=colorbar_kw,
                legend=legend,
                legend_kw=legend_kw,
            )
            return self
        if color is None:
            eff_fc = facecolor if facecolor is not None else fc
            if eff_fc is not None:
                if (
                    isinstance(eff_fc, (tuple, list))
                    and len(eff_fc) in (3, 4)
                    and all(isinstance(v, (int, float, np.number)) for v in eff_fc)
                ):
                    color = rgba_to_hex(
                        tuple(float(v) for v in eff_fc[:3]), include_alpha=False
                    )
                    if len(eff_fc) == 4:
                        alpha = float(eff_fc[3])
                else:
                    color = eff_fc
        else:
            color = _coerce_single_color(color)
        if alpha is None:
            alpha = 0.35
        raw_y1 = y1
        if y1 is None and data is None:
            raw_y1 = x
            y_probe = np.asarray(raw_y1)
            n_x = y_probe.shape[0] if y_probe.ndim >= 1 else 1
            x = np.arange(n_x, dtype=np.float64)

        ew = edgewidth if edgewidth is not None else linewidth
        is_stacked = bool(stack or stacked)
        eff_label = labels if labels is not None else label
        call_colors = self._resolve_call_cycle(cycle, cycle_kw)
        if call_colors is None and colors is not None:
            if isinstance(colors, str):
                call_colors = [colors]
            elif isinstance(colors, Sequence):
                call_colors = [str(c) for c in colors]
        if call_colors is None and isinstance(color, (list, tuple)):
            call_colors = [str(c) for c in color]

        if data is None and raw_y1 is not None:
            y1_probe = np.asarray(raw_y1)
            if y1_probe.ndim == 2:
                y_2d = np.asarray(y1_probe, dtype=np.float64)
                x_num, x_cats, x_dt = to_numeric_or_categorical(x)
                self._apply_auto_axis_types(x_cats, None, x_dt, False)
                if x is not None:
                    self._apply_temporal_x_ticks(x, x_num, x_dt)
                mat = (
                    y_2d
                    if y_2d.shape[0] == x_num.size
                    else (y_2d.T if y_2d.shape[1] == x_num.size else y_2d)
                )
                n_cols = mat.shape[1]
                if isinstance(eff_label, (list, tuple)):
                    col_labels = [str(l) if l is not None else None for l in eff_label]
                elif hasattr(raw_y1, "columns") and eff_label is None:
                    col_labels = [str(c) for c in raw_y1.columns]
                else:
                    col_labels = [
                        str(eff_label) if (eff_label is not None and i == 0) else None
                        for i in range(n_cols)
                    ]

                if np.isscalar(y2):
                    base = np.full(x_num.size, float(y2), dtype=np.float64)
                else:
                    y2_num, _, _ = to_numeric_or_categorical(y2)
                    base = np.broadcast_to(
                        np.asarray(y2_num, dtype=np.float64), (x_num.size,)
                    ).copy()

                cum = base.copy()
                single_color = color if isinstance(color, str) else None
                fb_handles: list[_ArtistHandle] = []
                for col_idx in range(n_cols):
                    col_vals = mat[:, col_idx]
                    if is_stacked:
                        y_low = cum.copy()
                        cum = cum + col_vals
                        y_high = cum.copy()
                    else:
                        y_low = base
                        y_high = col_vals
                    col_color = (
                        single_color
                        if single_color is not None
                        else (
                            call_colors[col_idx % len(call_colors)]
                            if call_colors
                            else None
                        )
                    )
                    col_lbl = col_labels[col_idx] if col_idx < len(col_labels) else None
                    self._handle.add_fill_between(
                        self._id,
                        x_num,
                        y_high,
                        y2=y_low,
                        color=col_color,
                        alpha=float(alpha),
                        edgecolor=edgecolor,
                        edgewidth=ew,
                        label=col_lbl,
                        zorder=zorder,
                        hatch=hatch,
                    )
                    fb_handles.append(
                        _ArtistHandle(
                            self,
                            kind="patch",
                            label=col_lbl,
                            color=col_color,
                            alpha=float(alpha),
                        )
                    )
                self.collections.extend(fb_handles)
                self._maybe_add_guides(
                    None,
                    colorbar=colorbar,
                    colorbar_kw=colorbar_kw,
                    legend=legend,
                    legend_kw=legend_kw,
                )
                return _ArtistList(self, fb_handles)

        gx, gy1 = extract_xy(data=data, x=x, y=raw_y1)
        if gx is None or gy1 is None:
            raise ValueError("fill_between() requires x and y1")
        if data is not None and isinstance(y2, str):
            gy2 = extract_1d_values(data=data, key_or_values=y2)
        else:
            gy2 = y2

        x_num, x_cats, x_dt = to_numeric_or_categorical(gx)
        y1_num, _, y_dt = to_numeric_or_categorical(gy1)
        if len(y1_num) == 1 and len(x_num) > 1:
            y1_num = np.full(len(x_num), float(y1_num[0]), dtype=np.float64)
        self._apply_auto_axis_types(x_cats, None, x_dt, y_dt)

        single_col = color if isinstance(color, str) or color is None else str(color)
        single_lbl = str(eff_label) if eff_label is not None else None
        if ew is None and lw is not None:
            ew = float(lw)

        def _apply_step_fill(
            xa: np.ndarray, y1a: np.ndarray, y2a: np.ndarray
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            if step is None or xa.size < 2:
                return xa, y1a, y2a
            mode = str(step).strip().lower()
            if mode in ("steps-pre", "pre"):
                mode = "pre"
            elif mode in ("steps-post", "post", "steps"):
                mode = "post"
            elif mode in ("steps-mid", "mid"):
                mode = "mid"
            elif mode in ("", "none", "default"):
                return xa, y1a, y2a
            else:
                raise ValueError(
                    f"step must be 'pre', 'post', 'mid', or None; got {step!r}"
                )
            n = xa.size
            if mode == "pre":
                xn = np.empty(2 * n - 1, dtype=np.float64)
                xn[0::2] = xa
                xn[1::2] = xa[:-1]
                y1n = np.empty(2 * n - 1, dtype=np.float64)
                y1n[0] = y1a[0]
                y1n[1::2] = y1a[1:]
                y1n[2::2] = y1a[1:]
                y2n = np.empty(2 * n - 1, dtype=np.float64)
                y2n[0] = y2a[0]
                y2n[1::2] = y2a[1:]
                y2n[2::2] = y2a[1:]
                return xn, y1n, y2n
            if mode == "post":
                xn = np.empty(2 * n - 1, dtype=np.float64)
                xn[0::2] = xa
                xn[1::2] = xa[1:]
                y1n = np.empty(2 * n - 1, dtype=np.float64)
                y1n[:-1:2] = y1a[:-1]
                y1n[1::2] = y1a[:-1]
                y1n[-1] = y1a[-1]
                y2n = np.empty(2 * n - 1, dtype=np.float64)
                y2n[:-1:2] = y2a[:-1]
                y2n[1::2] = y2a[:-1]
                y2n[-1] = y2a[-1]
                return xn, y1n, y2n
            xm = 0.5 * (xa[:-1] + xa[1:])
            xn = np.empty(2 * n, dtype=np.float64)
            xn[0] = xa[0]
            xn[1:-1:2] = xm
            xn[2:-1:2] = xm
            xn[-1] = xa[-1]
            return xn, np.repeat(y1a, 2), np.repeat(y2a, 2)

        if where is not None or negpos:
            x_arr = np.asarray(x_num, dtype=np.float64)
            y1_arr = np.asarray(y1_num, dtype=np.float64)
            if np.isscalar(gy2):
                y2_arr = np.full_like(y1_arr, float(gy2))
            else:
                y2_num, _, _ = to_numeric_or_categorical(gy2)
                y2_arr = np.broadcast_to(
                    np.asarray(y2_num, dtype=np.float64), y1_arr.shape
                ).copy()

            base_mask = (
                np.ones(x_arr.size, dtype=bool)
                if where is None
                else np.broadcast_to(np.asarray(where, dtype=bool), x_arr.shape)
            )

            def _emit_masked(
                mask: np.ndarray, seg_color: str | None, seg_label: str | None
            ) -> str | None:
                runs = _contiguous_true_runs(mask)
                emitted = False
                resolved_seg_col = seg_color
                n_pts = x_arr.size
                for s, e in runs:
                    xs_seg = x_arr[s:e]
                    y1s_seg = y1_arr[s:e]
                    y2s_seg = y2_arr[s:e]
                    if interpolate:
                        # False -> True boundary (s - 1, s)
                        if s > 0:
                            d0 = float(y1_arr[s - 1] - y2_arr[s - 1])
                            d1 = float(y1_arr[s] - y2_arr[s])
                            if (
                                math.isfinite(d0)
                                and math.isfinite(d1)
                                and (d0 * d1 < 0.0 or (d0 == 0.0 and d1 != 0.0))
                            ):
                                t = d0 / (d0 - d1)
                                xc = float(x_arr[s - 1]) + t * float(
                                    x_arr[s] - x_arr[s - 1]
                                )
                                yc = float(y1_arr[s - 1]) + t * float(
                                    y1_arr[s] - y1_arr[s - 1]
                                )
                                xs_seg = np.concatenate(([xc], xs_seg))
                                y1s_seg = np.concatenate(([yc], y1s_seg))
                                y2s_seg = np.concatenate(([yc], y2s_seg))
                        # True -> False boundary (e - 1, e)
                        if e < n_pts:
                            d0 = float(y1_arr[e - 1] - y2_arr[e - 1])
                            d1 = float(y1_arr[e] - y2_arr[e])
                            if (
                                math.isfinite(d0)
                                and math.isfinite(d1)
                                and (d0 * d1 < 0.0 or (d1 == 0.0 and d0 != 0.0))
                            ):
                                t = d0 / (d0 - d1)
                                xc = float(x_arr[e - 1]) + t * float(
                                    x_arr[e] - x_arr[e - 1]
                                )
                                yc = float(y1_arr[e - 1]) + t * float(
                                    y1_arr[e] - y1_arr[e - 1]
                                )
                                xs_seg = np.concatenate((xs_seg, [xc]))
                                y1s_seg = np.concatenate((y1s_seg, [yc]))
                                y2s_seg = np.concatenate((y2s_seg, [yc]))
                    if xs_seg.size < 2:
                        continue
                    if resolved_seg_col is None:
                        resolved_seg_col = self._handle.next_cycle_color(self._id)
                    xs, y1s, y2s = _apply_step_fill(xs_seg, y1s_seg, y2s_seg)
                    self._handle.add_fill_between(
                        self._id,
                        xs,
                        y1s,
                        y2=y2s,
                        color=resolved_seg_col,
                        alpha=float(alpha),
                        edgecolor=edgecolor,
                        edgewidth=ew,
                        label=seg_label if not emitted else None,
                        zorder=zorder,
                        hatch=hatch,
                    )
                    emitted = True
                return resolved_seg_col

            if negpos:
                pos_col = poscolor if poscolor is not None else "#d62728"
                neg_col = negcolor if negcolor is not None else "#1f77b4"
                _emit_masked(base_mask & (y1_arr >= y2_arr), pos_col, single_lbl)
                _emit_masked(base_mask & (y1_arr < y2_arr), neg_col, None)
            else:
                single_col = _emit_masked(base_mask, single_col, single_lbl)
        else:
            x_arr = np.asarray(x_num, dtype=np.float64)
            y1_arr = np.asarray(y1_num, dtype=np.float64)
            y1_fin = np.isfinite(y1_arr)
            y2_fin = (
                np.isfinite(np.asarray(gy2, dtype=np.float64))
                if gy2 is not None
                else np.ones_like(y1_fin, dtype=bool)
            )
            x_fin = np.isfinite(x_arr)
            finite_mask = x_fin & y1_fin & y2_fin
            if np.any(finite_mask):
                if not np.all(finite_mask):
                    if np.isscalar(gy2):
                        y2_arr = np.full_like(y1_arr, float(gy2))
                    else:
                        y2_num, _, _ = to_numeric_or_categorical(gy2)
                        y2_arr = np.broadcast_to(
                            np.asarray(y2_num, dtype=np.float64), y1_arr.shape
                        ).copy()
                    seg_col = (
                        single_col
                        if single_col is not None
                        else self._handle.next_cycle_color(self._id)
                    )
                    emitted = False
                    i = 0
                    n_pts = finite_mask.size
                    while i < n_pts:
                        if not finite_mask[i]:
                            i += 1
                            continue
                        j = i + 1
                        while j < n_pts and finite_mask[j]:
                            j += 1
                        sx = x_arr[i:j]
                        sy1 = y1_arr[i:j]
                        sy2 = y2_arr[i:j]
                        if step is not None:
                            sx, sy1, sy2 = _apply_step_fill(sx, sy1, sy2)
                        self._handle.add_fill_between(
                            self._id,
                            sx,
                            sy1,
                            y2=sy2,
                            color=seg_col,
                            alpha=float(alpha),
                            edgecolor=edgecolor,
                            edgewidth=ew,
                            label=single_lbl if not emitted else None,
                            zorder=zorder,
                            hatch=hatch,
                        )
                        emitted = True
                        i = j
                else:
                    if step is not None:
                        if np.isscalar(gy2):
                            y2_arr = np.full_like(y1_arr, float(gy2))
                        else:
                            y2_num, _, _ = to_numeric_or_categorical(gy2)
                            y2_arr = np.broadcast_to(
                                np.asarray(y2_num, dtype=np.float64), y1_arr.shape
                            ).copy()
                        x_out, y1_out, y2_out = _apply_step_fill(x_arr, y1_arr, y2_arr)
                    else:
                        x_out, y1_out, y2_out = x_num, y1_num, gy2
                    self._handle.add_fill_between(
                        self._id,
                        x_out,
                        y1_out,
                        y2=y2_out,
                        color=single_col,
                        alpha=float(alpha),
                        edgecolor=edgecolor,
                        edgewidth=ew,
                        label=single_lbl,
                        zorder=zorder,
                        hatch=hatch,
                    )

        fb_handle = _ArtistHandle(
            self,
            kind="patch",
            label=single_lbl,
            color=single_col,
            edgecolor=edgecolor,
            linewidth=ew,
            alpha=float(alpha),
            hatch=hatch,
        )
        self.collections.append(fb_handle)
        self._maybe_add_guides(
            None,
            colorbar=colorbar,
            colorbar_kw=colorbar_kw,
            legend=legend,
            legend_kw=legend_kw,
        )
        return fb_handle

    def errorbar(
        self,
        x: Any,
        y: Any,
        yerr: Any = None,
        xerr: Any = None,
        fmt: str = "",
        *,
        ecolor: str | None = None,
        elinewidth: float | None = None,
        capsize: float = 3.0,
        capthick: float | None = None,
        linestyle: Any = None,
        ls: Any = None,
        data: Any = None,
        color: str | None = None,
        c: str | None = None,
        linewidth: float | None = None,
        lw: float | None = None,
        marker: str | None = None,
        markersize: float | None = None,
        ms: float | None = None,
        mfc: str | None = None,
        markerfacecolor: str | None = None,
        mec: str | None = None,
        markeredgecolor: str | None = None,
        mew: float | None = None,
        markeredgewidth: float | None = None,
        alpha: float = 1.0,
        label: str | None = None,
        zorder: int | None = None,
        **extra_kwargs: Any,
    ) -> Axes:
        """Plot data points with symmetric or asymmetric horizontal and/or vertical error bars.

        Parameters
        ----------
        x, y : array-like
            Data point coordinates (or column names when ``data=`` is provided).
        yerr, xerr : float or array-like, optional
            Scalar, 1D symmetric, or ``(2, N)`` asymmetric error extents.
        fmt : str, default ""
            Matplotlib format string for data points/line (e.g. ``"o"``, ``"r--s"``, ``"none"``).
        ecolor : str, optional
            Stroke color for error bars (defaults to data color).
        elinewidth, capthick : float, optional
            Error bar stem and cap line width in points.
        capsize : float, default 3.0
            Error bar cap half-length in points.
        marker, color, linestyle, label : Any, optional
            Marker symbol, stroke color, connecting line style, and legend label.

        Returns
        -------
        Axes
            This axes for chaining.

        Example
        -------
        >>> fig, ax = plt.subplots()
        >>> ax.errorbar(x, y, yerr=sigma, fmt="o", ecolor="red", capsize=3.0, label="Obs")
        """
        gx, gy = extract_xy(data=data, x=x, y=y)
        if gx is None or gy is None:
            raise ValueError("errorbar() requires x and y")
        if data is not None and isinstance(xerr, str):
            xerr = extract_1d_values(data=data, key_or_values=xerr)
        if data is not None and isinstance(yerr, str):
            yerr = extract_1d_values(data=data, key_or_values=yerr)

        x_num, x_cats, x_dt = to_numeric_or_categorical(gx)
        y_num, y_cats, y_dt = to_numeric_or_categorical(gy)
        self._apply_auto_axis_types(x_cats, y_cats, x_dt, y_dt)

        def _split_err(
            err: Any, n_pts: int
        ) -> tuple[np.ndarray | None, np.ndarray | None]:
            """Return ``(err_high, err_low)`` preserving exact data coordinates."""
            if err is None:
                return None, None
            arr = np.asarray(err, dtype=np.float64)
            if arr.ndim == 0:
                return np.full(n_pts, float(arr), dtype=np.float64), None
            if arr.ndim == 2 and arr.shape[0] == 2:
                lo = arr[0].ravel()
                hi = arr[1].ravel()
                if np.array_equal(lo, hi):
                    return hi, None
                return hi, lo
            if arr.ndim == 1 and arr.size == 2 and n_pts == 1:
                lo = np.asarray([arr[0]], dtype=np.float64)
                hi = np.asarray([arr[1]], dtype=np.float64)
                if np.array_equal(lo, hi):
                    return hi, None
                return hi, lo
            return arr.ravel(), None

        eff_xerr_hi, eff_xerr_lo = _split_err(xerr, x_num.size)
        eff_yerr_hi, eff_yerr_lo = _split_err(yerr, y_num.size)

        fmt_str = str(fmt).strip() if fmt is not None else ""
        fmt_is_none = fmt_str.lower() == "none"
        fmt_col, fmt_mk, fmt_ls = (
            _parse_mpl_fmt(fmt_str)
            if (fmt_str and not fmt_is_none)
            else (None, None, None)
        )

        eff_eb_lw = linewidth if linewidth is not None else lw
        if eff_eb_lw is not None:
            eff_eb_lw = float(np.asarray(eff_eb_lw).ravel()[0])
        eff_eb_ms = markersize if markersize is not None else ms
        if eff_eb_ms is not None:
            eff_eb_ms = float(np.asarray(eff_eb_ms).ravel()[0])
        eff_eb_alpha = 1.0 if alpha is None else float(np.asarray(alpha).ravel()[0])
        eff_capsize = float(np.asarray(capsize).ravel()[0])
        eff_elinewidth = float(elinewidth) if elinewidth is not None else None
        eff_capthick = float(capthick) if capthick is not None else None

        if fmt_is_none:
            eff_ls_str, eff_dash_pattern, eff_dash_offset = "none", None, None
            eff_mk: str | None = "none"
        else:
            raw_ls = linestyle if linestyle is not None else ls
            if raw_ls is None:
                if fmt_str:
                    raw_ls = fmt_ls if fmt_ls is not None else "none"
                else:
                    raw_ls = "-"
            eff_ls_str, eff_dash_pattern, eff_dash_offset = (
                _normalize_linestyle_and_dashes(
                    raw_ls, dashes=extra_kwargs.get("dashes")
                )
            )

            eff_mk = marker
            if eff_mk is None:
                if fmt_str:
                    eff_mk = fmt_mk if fmt_mk is not None else "none"
                else:
                    eff_mk = "o"

        eff_data_color = _coerce_single_color(
            color if color is not None else (c if c is not None else fmt_col)
        )
        eff_ecolor = _coerce_single_color(ecolor) if ecolor is not None else None
        eff_mfc = _coerce_single_color(
            markerfacecolor if markerfacecolor is not None else mfc
        )
        eff_mec = _coerce_single_color(
            markeredgecolor if markeredgecolor is not None else mec
        )
        eff_mew = (
            float(markeredgewidth)
            if markeredgewidth is not None
            else (float(mew) if mew is not None else None)
        )

        has_line = not (
            isinstance(eff_ls_str, str)
            and eff_ls_str.strip().lower() in ("none", "", " ")
            and eff_dash_pattern is None
        )
        has_marker = not (
            isinstance(eff_mk, str) and eff_mk.strip().lower() in ("none", "", " ")
        )

        def _err_arg(arr: np.ndarray | None) -> Any:
            if arr is None:
                return None
            return float(arr.ravel()[0]) if arr.size == 1 else arr

        xerr_hi_arg = _err_arg(eff_xerr_hi)
        xerr_lo_arg = _err_arg(eff_xerr_lo)
        yerr_hi_arg = _err_arg(eff_yerr_hi)
        yerr_lo_arg = _err_arg(eff_yerr_lo)

        use_simple_errorbar = (
            eff_mfc is None
            and eff_mec is None
            and eff_mew is None
            and has_line
            and eff_ls_str in ("-", "solid")
            and eff_dash_pattern is None
        )

        if use_simple_errorbar:
            self._handle.add_errorbar(
                self._id,
                x_num,
                y_num,
                xerr=xerr_hi_arg,
                yerr=yerr_hi_arg,
                xerr_low=xerr_lo_arg,
                yerr_low=yerr_lo_arg,
                color=eff_data_color,
                ecolor=eff_ecolor,
                elinewidth=eff_elinewidth,
                capthick=eff_capthick,
                linewidth=eff_eb_lw,
                capsize=eff_capsize,
                marker=eff_mk,
                markersize=eff_eb_ms,
                alpha=eff_eb_alpha,
                label=label,
                zorder=zorder,
            )
            eff_handle_col = eff_data_color
        else:
            if eff_data_color is None:
                eff_data_color = self._handle.next_cycle_color(self._id)
            bar_color = eff_ecolor if eff_ecolor is not None else eff_data_color
            eff_handle_col = eff_data_color if (has_line or has_marker) else bar_color
            eb_label = label if not (has_line or has_marker) else None

            # Draw native error bars + caps with linewidth=0.0 so Rust suppresses any solid connecting line
            self._handle.add_errorbar(
                self._id,
                x_num,
                y_num,
                xerr=xerr_hi_arg,
                yerr=yerr_hi_arg,
                xerr_low=xerr_lo_arg,
                yerr_low=yerr_lo_arg,
                color=bar_color,
                ecolor=bar_color,
                elinewidth=eff_elinewidth,
                capthick=eff_capthick,
                linewidth=0.0,
                capsize=eff_capsize,
                marker="none",
                markersize=0.0,
                alpha=eff_eb_alpha,
                label=eb_label,
                zorder=zorder,
            )

            # Draw data connecting line and/or markers at exact unmodified (x_num, y_num)
            if has_line or has_marker:
                self._handle.add_line(
                    self._id,
                    x_num,
                    y_num,
                    label=label,
                    color=eff_data_color,
                    linewidth=eff_eb_lw,
                    linestyle=eff_ls_str if has_line else "none",
                    marker=eff_mk if has_marker else "none",
                    markersize=eff_eb_ms,
                    markerfacecolor=eff_mfc,
                    markeredgecolor=eff_mec,
                    markeredgewidth=eff_mew,
                    dash_pattern=eff_dash_pattern if has_line else None,
                    dash_offset=eff_dash_offset if has_line else None,
                    alpha=eff_eb_alpha,
                    zorder=zorder,
                )

        eb_handle = _ArtistHandle(
            self,
            kind="line",
            label=label,
            color=eff_handle_col,
            linewidth=eff_eb_lw,
            linestyle=eff_ls_str if has_line else "none",
            marker=eff_mk if has_marker else "none",
            markersize=eff_eb_ms,
            markerfacecolor=eff_mfc,
            markeredgecolor=eff_mec,
            markeredgewidth=eff_mew,
            alpha=eff_eb_alpha,
        )
        self.lines.append(eb_handle)
        return self

    def imshow(
        self,
        X: Any = None,
        *,
        z: Any = None,
        data: Any = None,
        cmap: Any = None,
        colormap: Any = None,
        colors: Any = None,
        cmap_kw: dict[str, Any] | None = None,
        sequential: bool = False,
        cyclic: bool = False,
        diverging: bool | None = None,
        qualitative: bool = False,
        vmin: float | None = None,
        vmax: float | None = None,
        vcenter: float | None = None,
        norm: Any = None,
        norm_kw: dict[str, Any] | None = None,
        levels: Any = None,
        values: Any = None,
        discrete: bool | None = None,
        robust: bool | float | tuple[float, float] | None = None,
        symmetric: bool = False,
        positive: bool = False,
        negative: bool = False,
        nozero: bool = False,
        extend: str | None = None,
        extent: Sequence[float] | None = None,
        origin: str = "upper",
        origin_lower: bool | None = None,
        interpolation: str = "nearest",
        slices: Sequence[str | int] | None = None,
        transform: Any = None,
        inbounds: bool | None = None,
        autoformat: bool = True,
        alpha: float = 1.0,
        label: str | None = None,
        labels: Any = None,
        labels_kw: Mapping[str, Any] | None = None,
        zorder: int | None = None,
        colorbar: Any = None,
        colorbar_kw: dict[str, Any] | None = None,
        legend: Any = None,
        legend_kw: dict[str, Any] | None = None,
        **extra_kwargs: Any,
    ) -> Mappable:
        """Display a 2D raster image (or sliced ND array) with colormap normalization.

        Parameters
        ----------
        X : 2D/3D array-like
            Scalar image ``(M, N)`` or RGB/RGBA array ``(M, N, 3|4)``.
        cmap, vmin, vmax, norm : Any, optional
            Colormap name/object and scalar normalization bounds.
        extent : sequence of 4 floats, optional
            Bounding box ``(xmin, xmax, ymin, ymax)`` in data coordinates.
        origin : {"upper", "lower"}, default "upper"
            Place row 0 at the top or bottom of the axes.
        interpolation : str, default "nearest"
            Resampling filter (``"nearest"`` or ``"bilinear"``).

        Returns
        -------
        Mappable
            Color-mapped handle usable with ``ax.colorbar(m)`` or ``fig.colorbar(m)``.

        Example
        -------
        >>> fig, ax = plt.subplots()
        >>> m = ax.imshow(img, cmap="magma", origin="lower"); ax.colorbar(m)
        """
        src_obj = X if X is not None else z
        if data is not None and isinstance(src_obj, str):
            src_obj = data[src_obj]
        auto_cbar_label: str | None = None
        x_coord_im: np.ndarray | None = None
        y_coord_im: np.ndarray | None = None
        autoformat_im = bool(extra_kwargs.pop("autoformat", True))
        if _is_duck_xarray_dataarray(src_obj):
            da_im = src_obj
            dims_im = tuple(getattr(da_im, "dims", ()))
            coords_im = getattr(da_im, "coords", {})
            if autoformat_im:
                auto_cbar_label = _format_xarray_label(da_im)
            if len(dims_im) >= 2:
                dim_y_im, dim_x_im = dims_im[0], dims_im[1]
                if autoformat_im:
                    xl_im = (
                        _format_xarray_label(
                            coords_im[dim_x_im], fallback=str(dim_x_im)
                        )
                        if dim_x_im in coords_im
                        else str(dim_x_im)
                    )
                    yl_im = (
                        _format_xarray_label(
                            coords_im[dim_y_im], fallback=str(dim_y_im)
                        )
                        if dim_y_im in coords_im
                        else str(dim_y_im)
                    )
                    self._apply_autoformat_labels(xl_im, yl_im)
                if dim_x_im in coords_im:
                    cx_raw = np.asarray(
                        getattr(coords_im[dim_x_im], "values", coords_im[dim_x_im])
                    ).ravel()
                    if cx_raw.dtype.kind in "iuf" and cx_raw.size >= 2:
                        x_coord_im = cx_raw.astype(np.float64)
                if dim_y_im in coords_im:
                    cy_raw = np.asarray(
                        getattr(coords_im[dim_y_im], "values", coords_im[dim_y_im])
                    ).ravel()
                    if cy_raw.dtype.kind in "iuf" and cy_raw.size >= 2:
                        y_coord_im = cy_raw.astype(np.float64)
            src_obj = da_im.values
        arr = np.asarray(src_obj, dtype=np.float64)
        if slices is not None:
            arr = _slice_nd_plane(arr, slices)
        if arr.ndim != 2:
            raise ValueError(
                f"imshow() expects a 2D array (or ND array with slices=), got {arr.ndim}D"
            )
        orig_low = (
            bool(origin_lower)
            if origin_lower is not None
            else str(origin).strip().lower() == "lower"
        )
        nrows_im, ncols_im = arr.shape
        ext = [float(v) for v in extent] if extent is not None else None
        if ext is None and x_coord_im is not None and y_coord_im is not None:
            x_inc = x_coord_im
            y_inc = y_coord_im
            if x_inc[0] > x_inc[-1]:
                arr = arr[:, ::-1]
                x_inc = x_inc[::-1]
            if y_inc[0] > y_inc[-1]:
                arr = arr[::-1, :]
                y_inc = y_inc[::-1]
            ext = [
                float(x_inc[0]),
                float(x_inc[-1]),
                float(y_inc[0]),
                float(y_inc[-1]),
            ]
            if origin_lower is None and str(origin).strip().lower() == "upper":
                orig_low = True
        if autoformat_im and (x_coord_im is not None or y_coord_im is not None):
            self._maybe_auto_reverse(x_arr=x_coord_im, y_arr=y_coord_im)
        is_geo_ax = self._is_geo_projection()
        if _is_wcs_transform(transform):
            src = arr if orig_low else arr[::-1, :]
            if ext is not None and len(ext) == 4:
                x_1d = np.linspace(ext[0], ext[1], src.shape[1])
                y_1d = np.linspace(ext[2], ext[3], src.shape[0])
            else:
                x_1d = None
                y_1d = None
            px_1d, py_1d, arr = _reproject_wcs_2d_grid(self, x_1d, y_1d, src, transform)
            ext = [float(px_1d[0]), float(px_1d[-1]), float(py_1d[0]), float(py_1d[-1])]
            orig_low = True
        elif is_geo_ax:
            # On GeoAxes, Rust defaults extent=None to global [-180, 180, -90, 90].
            # Match Cartopy/UltraPlot: respect extent and transform so small arrays aren't stretched globally.
            if ext is None:
                geo_kind, geo_lonlim, geo_latlim = self._geo_projection_info()
                is_cyl = geo_kind in (
                    "equirectangular",
                    "platecarree",
                    "cyl",
                    "cylindrical",
                )
                if transform is not None:
                    t_name = f"{type(transform).__name__} {transform}".lower()
                    is_t_platecarree = (
                        ("platecarree" in t_name)
                        or ("cyl" in t_name)
                        or ("equirectangular" in t_name)
                    )
                    if is_t_platecarree and not is_cyl:
                        ext = [-180.0, 180.0, -90.0, 90.0]
                    elif not is_t_platecarree and not is_cyl:
                        # Projected CRS meters (e.g. transform=ax.projection on LCC): pixel coords are tiny in degrees
                        ext = [-0.001, 0.001, -0.001, 0.001]
                    else:
                        ext = [-0.5, float(ncols_im) - 0.5, -0.5, float(nrows_im) - 0.5]
                else:
                    if is_cyl:
                        ext = [-0.5, float(ncols_im) - 0.5, -0.5, float(nrows_im) - 0.5]
                    elif geo_lonlim is not None and geo_latlim is not None:
                        ext = [
                            geo_lonlim[0],
                            geo_lonlim[1],
                            geo_latlim[0],
                            geo_latlim[1],
                        ]
                    else:
                        ext = [-0.5, float(ncols_im) - 0.5, -0.5, float(nrows_im) - 0.5]
        else:
            # CartesianAxes imshow: default origin='upper' inverts y-axis (0 at top, nrows-1 at bottom)
            # and sets equal aspect unless explicitly overridden.
            if not orig_low:
                if ext is None:
                    ext = [-0.5, float(ncols_im) - 0.5, float(nrows_im) - 0.5, -0.5]
                    if not self._user_ylim and not self._user_invert_y:
                        self._invert_y = True
                        self._handle.format_axes(self._id, invert_y=True)
                elif len(ext) == 4 and ext[2] > ext[3]:
                    if not self._user_ylim and not self._user_invert_y:
                        self._invert_y = True
                        self._handle.format_axes(self._id, invert_y=True)
            req_aspect = extra_kwargs.get("aspect", None)
            if req_aspect is not None:
                self._handle.format_axes(self._id, aspect=req_aspect)
            elif not self._user_aspect and not self._wcs_frame:
                self._handle.format_axes(self._id, aspect=1.0)

        # inbounds=True: compute auto vmin/vmax from the visible slice inside xlim/ylim
        arr_for_style = arr
        eff_inbounds = bool(inbounds) if inbounds is not None else False
        if eff_inbounds and not is_geo_ax and (self._user_xlim or self._user_ylim):
            ex0, ex1, ey0, ey1 = (
                ext
                if (ext is not None and len(ext) == 4)
                else [-0.5, float(ncols_im) - 0.5, -0.5, float(nrows_im) - 0.5]
            )
            xc = np.linspace(ex0, ex1, ncols_im)
            yc = np.linspace(ey0, ey1, nrows_im)
            xmask = np.ones(ncols_im, dtype=bool)
            ymask = np.ones(nrows_im, dtype=bool)
            if self._user_xlim:
                xlo, xhi = self.get_xlim()
                xmask = (xc >= min(xlo, xhi)) & (xc <= max(xlo, xhi))
            if self._user_ylim:
                ylo, yhi = self.get_ylim()
                ymask = (yc >= min(ylo, yhi)) & (yc <= max(ylo, yhi))
            if np.any(xmask) and np.any(ymask):
                arr_for_style = arr[np.ix_(ymask, xmask)]

        mappable = self._resolve_2d_style(
            arr_for_style,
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
        if auto_cbar_label is not None:
            mappable.cbar_label = auto_cbar_label
        arr = np.ascontiguousarray(arr, dtype=np.float64)
        self._handle.add_image(
            self._id,
            arr,
            extent=ext,
            colormap=mappable.colormap,
            vmin=mappable.vmin,
            vmax=mappable.vmax,
            origin_lower=orig_low,
            interpolation=interpolation,
            alpha=float(alpha),
            label=label,
            zorder=zorder,
        )
        if labels:
            eff_ext = (
                ext
                if (ext is not None and len(ext) == 4)
                else [-0.5, float(ncols_im) - 0.5, -0.5, float(nrows_im) - 0.5]
            )
            ex0, ex1, ey0, ey1 = eff_ext
            x_centers = ex0 + (np.arange(ncols_im, dtype=np.float64) + 0.5) * (
                ex1 - ex0
            ) / float(max(1, ncols_im))
            if orig_low:
                y_centers = ey0 + (np.arange(nrows_im, dtype=np.float64) + 0.5) * (
                    ey1 - ey0
                ) / float(max(1, nrows_im))
            else:
                y_centers = ey1 + (np.arange(nrows_im, dtype=np.float64) + 0.5) * (
                    ey0 - ey1
                ) / float(max(1, nrows_im))
            self._annotate_2d_cells(
                arr,
                x_centers,
                y_centers,
                mappable,
                alpha=float(alpha),
                labels=labels,
                labels_kw=labels_kw,
            )
        self._maybe_add_guides(
            mappable,
            colorbar=colorbar,
            colorbar_kw=colorbar_kw,
            legend=legend,
            legend_kw=legend_kw,
        )
        return mappable

    def pcolormesh(
        self,
        *args: Any,
        x: Any = None,
        y: Any = None,
        z: Any = None,
        data: Any = None,
        transpose: bool = False,
        cmap: Any = None,
        colormap: Any = None,
        colors: Any = None,
        cmap_kw: dict[str, Any] | None = None,
        sequential: bool = False,
        cyclic: bool = False,
        diverging: bool | None = None,
        qualitative: bool = False,
        vmin: float | None = None,
        vmax: float | None = None,
        vcenter: float | None = None,
        norm: Any = None,
        norm_kw: dict[str, Any] | None = None,
        levels: Any = None,
        values: Any = None,
        discrete: bool | None = None,
        robust: bool | float | tuple[float, float] | None = None,
        symmetric: bool = False,
        positive: bool = False,
        negative: bool = False,
        nozero: bool = False,
        extend: str | None = None,
        globe: bool = False,
        slices: Sequence[str | int] | None = None,
        transform: Any = None,
        inbounds: bool | None = None,
        autoformat: bool = True,
        alpha: float | None = 1.0,
        edgecolor: Any = None,
        edgecolors: Any = None,
        ec: Any = None,
        linewidth: float | None = None,
        linewidths: float | None = None,
        lw: float | None = None,
        label: str | None = None,
        labels: Any = None,
        labels_kw: Mapping[str, Any] | None = None,
        zorder: int | None = None,
        colorbar: Any = None,
        colorbar_kw: dict[str, Any] | None = None,
        legend: Any = None,
        legend_kw: dict[str, Any] | None = None,
        **extra_kwargs: Any,
    ) -> Mappable:
        """Plot a 2D pseudocolor quadrilateral mesh on rectilinear or cell-edge coordinates.

        Parameters
        ----------
        *args : array-like
            ``(Z,)`` or ``(X, Y, Z)`` coordinates and 2D scalar field.
        cmap, vmin, vmax, levels, norm : Any, optional
            Colormap, bounds, discrete level boundaries, or ``Norm``.
        diverging, symmetric, robust : bool or float, optional
            UltraPlot smart normalization controls.
        extend : {"neither", "min", "max", "both"}, optional
            Out-of-range colorbar extension arrows.

        Returns
        -------
        Mappable
            Color-mapped handle usable with ``colorbar(...)``.

        Example
        -------
        >>> fig, ax = plt.subplots()
        >>> m = ax.pcolormesh(x, y, z, cmap="RdBu_r", symmetric=True); ax.colorbar(m)
        """
        _mode_count = sum(bool(f) for f in (sequential, cyclic, diverging, qualitative))
        if _mode_count > 1:
            import warnings as _warnings

            _warnings.warn(
                "Conflicting colormap mode flags (sequential/diverging/cyclic/qualitative); using first active mode.",
                UserWarning,
                stacklevel=2,
            )
        if qualitative and discrete is False:
            import warnings as _warnings

            _warnings.warn(
                "Ignoring discrete=False with qualitative=True.",
                UserWarning,
                stacklevel=2,
            )
        eff_args = list(args)
        if not eff_args and z is not None:
            if x is not None and y is not None:
                eff_args = [x, y, z]
            else:
                eff_args = [z]
        if data is not None:
            eff_args = [data[a] if isinstance(a, str) else a for a in eff_args]

        auto_cbar_label_pm: str | None = None
        if len(eff_args) == 1:
            z_src = eff_args[0]
            x_coord_arr = None
            y_coord_arr = None
            if _is_duck_xarray_dataarray(z_src):
                da = z_src
                dims = tuple(getattr(da, "dims", ()))
                coords = getattr(da, "coords", {})
                if autoformat:
                    auto_cbar_label_pm = _format_xarray_label(da)
                z_arr = np.asarray(da.values, dtype=np.float64)
                if transpose:
                    z_arr = z_arr.T
                    dims = tuple(reversed(dims))
                if len(dims) >= 2:
                    if dims[1] in coords:
                        x_coord_arr = np.asarray(
                            getattr(coords[dims[1]], "values", coords[dims[1]]),
                            dtype=np.float64,
                        ).ravel()
                    if dims[0] in coords:
                        y_coord_arr = np.asarray(
                            getattr(coords[dims[0]], "values", coords[dims[0]]),
                            dtype=np.float64,
                        ).ravel()
                    if autoformat:
                        xl = (
                            _format_xarray_label(coords[dims[1]], fallback=str(dims[1]))
                            if dims[1] in coords
                            else str(dims[1])
                        )
                        yl = (
                            _format_xarray_label(coords[dims[0]], fallback=str(dims[0]))
                            if dims[0] in coords
                            else str(dims[0])
                        )
                        self._apply_autoformat_labels(xl, yl)
                        self._maybe_auto_reverse(x_arr=x_coord_arr, y_arr=y_coord_arr)
                z = z_arr
            else:
                z = np.asarray(z_src, dtype=np.float64)
                if transpose:
                    z = z.T
            if slices is not None:
                z = _slice_nd_plane(z, slices)
            if _is_wcs_transform(transform):
                px_1d, py_1d, z = _reproject_wcs_2d_grid(
                    self, x_coord_arr, y_coord_arr, z, transform
                )
                x_edges = _centers_to_edges(px_1d)
                y_edges = _centers_to_edges(py_1d)
            else:
                nrows, ncols = z.shape
                if x_coord_arr is not None and x_coord_arr.size in (ncols, ncols + 1):
                    x_edges = (
                        _centers_to_edges(x_coord_arr)
                        if x_coord_arr.size == ncols
                        else x_coord_arr
                    )
                else:
                    x_edges = np.arange(ncols + 1, dtype=np.float64) - 0.5
                if y_coord_arr is not None and y_coord_arr.size in (nrows, nrows + 1):
                    y_edges = (
                        _centers_to_edges(y_coord_arr)
                        if y_coord_arr.size == nrows
                        else y_coord_arr
                    )
                else:
                    y_edges = np.arange(nrows + 1, dtype=np.float64) - 0.5
        elif len(eff_args) == 3:
            x_raw = np.asarray(
                eff_args[0].values
                if _is_duck_xarray_dataarray(eff_args[0])
                else eff_args[0],
                dtype=np.float64,
            )
            y_raw = np.asarray(
                eff_args[1].values
                if _is_duck_xarray_dataarray(eff_args[1])
                else eff_args[1],
                dtype=np.float64,
            )
            if autoformat and _is_duck_xarray_dataarray(eff_args[2]):
                auto_cbar_label_pm = _format_xarray_label(eff_args[2])
            z = np.asarray(
                eff_args[2].values
                if _is_duck_xarray_dataarray(eff_args[2])
                else eff_args[2],
                dtype=np.float64,
            )
            if transpose:
                z = z.T
            if slices is not None:
                z = _slice_nd_plane(z, slices)
            nrows, ncols = z.shape
            x_1d = x_raw[0, :] if x_raw.ndim == 2 else x_raw
            y_1d = y_raw[:, 0] if y_raw.ndim == 2 else y_raw
            if _is_wcs_transform(transform):
                px_1d, py_1d, z = _reproject_wcs_2d_grid(self, x_1d, y_1d, z, transform)
                x_edges = _centers_to_edges(px_1d)
                y_edges = _centers_to_edges(py_1d)
            else:
                if autoformat:
                    self._maybe_auto_reverse(x_arr=x_1d, y_arr=y_1d)
                if globe:
                    x_1d, y_1d, z = _wrap_globe_grid(x_1d, y_1d, z)
                    nrows, ncols = z.shape
                x_edges = _centers_to_edges(x_1d) if x_1d.size == ncols else x_1d
                y_edges = _centers_to_edges(y_1d) if y_1d.size == nrows else y_1d
                # Keep QuadMesh edges ascending for Rust while preserving data alignment
                if x_edges.size >= 2 and float(x_edges[0]) > float(x_edges[-1]):
                    x_edges = x_edges[::-1].copy()
                    z = z[:, ::-1].copy()
                if y_edges.size >= 2 and float(y_edges[0]) > float(y_edges[-1]):
                    y_edges = y_edges[::-1].copy()
                    z = z[::-1, :].copy()
                if globe:
                    x_edges = np.clip(x_edges, -180.0, 180.0)
                    y_edges = np.clip(y_edges, -90.0, 90.0)
        else:
            raise TypeError("pcolormesh() expects (Z,) or (X, Y, Z)")

        # inbounds=True: compute auto vmin/vmax from cells inside current xlim/ylim
        z_for_style = z
        eff_inbounds = bool(inbounds) if inbounds is not None else False
        if eff_inbounds and (self._user_xlim or self._user_ylim):
            xc = 0.5 * (x_edges[:-1] + x_edges[1:])
            yc = 0.5 * (y_edges[:-1] + y_edges[1:])
            xmask = np.ones(xc.size, dtype=bool)
            ymask = np.ones(yc.size, dtype=bool)
            if self._user_xlim:
                xlo, xhi = self.get_xlim()
                xmask = (xc >= min(xlo, xhi)) & (xc <= max(xlo, xhi))
            if self._user_ylim:
                ylo, yhi = self.get_ylim()
                ymask = (yc >= min(ylo, yhi)) & (yc <= max(ylo, yhi))
            if np.any(xmask) and np.any(ymask):
                z_for_style = z[np.ix_(ymask, xmask)]

        mappable = self._resolve_2d_style(
            z_for_style,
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
        if auto_cbar_label_pm is not None:
            mappable.cbar_label = auto_cbar_label_pm
        x_edges = np.ascontiguousarray(x_edges, dtype=np.float64)
        y_edges = np.ascontiguousarray(y_edges, dtype=np.float64)
        z = np.ascontiguousarray(z, dtype=np.float64)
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
        resolved_lw: float | None = None
        if raw_lw is not None:
            if isinstance(raw_lw, (list, tuple, np.ndarray)):
                arr_lw = np.asarray(raw_lw, dtype=np.float64).ravel()
                if arr_lw.size > 0 and np.isfinite(arr_lw[0]):
                    resolved_lw = float(arr_lw[0])
            else:
                resolved_lw = float(raw_lw)
        self._handle.add_quadmesh(
            self._id,
            x_edges,
            y_edges,
            z,
            colormap=mappable.colormap,
            vmin=mappable.vmin,
            vmax=mappable.vmax,
            alpha=1.0 if alpha is None else float(alpha),
            edgecolor=resolved_ec,
            linewidth=resolved_lw,
            label=label,
            zorder=zorder,
        )
        self.collections.append(mappable)
        if labels:
            x_centers = 0.5 * (x_edges[:-1] + x_edges[1:])
            y_centers = 0.5 * (y_edges[:-1] + y_edges[1:])
            self._annotate_2d_cells(
                z,
                x_centers,
                y_centers,
                mappable,
                alpha=1.0 if alpha is None else float(alpha),
                labels=labels,
                labels_kw=labels_kw,
            )
        self._maybe_add_guides(
            mappable,
            colorbar=colorbar,
            colorbar_kw=colorbar_kw,
            legend=legend,
            legend_kw=legend_kw,
        )
        return mappable

    pcolor = pcolormesh
    pcolorfast = pcolormesh

    def _contour_impl(
        self,
        args: tuple[Any, ...],
        filled: bool,
        levels: Any,
        cmap: Any,
        colormap: Any,
        cmap_kw: dict[str, Any] | None,
        vmin: float | None,
        vmax: float | None,
        vcenter: float | None,
        norm: Any,
        norm_kw: dict[str, Any] | None,
        values: Any,
        discrete: bool | None,
        robust: bool | float | tuple[float, float] | None,
        symmetric: bool,
        positive: bool,
        negative: bool,
        nozero: bool,
        extend: str | None,
        linewidth: float,
        alpha: float,
        label: str | None,
        zorder: int | None,
        colorbar: Any,
        colorbar_kw: dict[str, Any] | None,
        legend: Any,
        legend_kw: dict[str, Any] | None,
        slices: Sequence[str | int] | None = None,
        transform: Any = None,
        cbar_label: str | None = None,
        autoformat: bool = True,
        linestyles: list[str] | None = None,
    ) -> Mappable:
        if len(args) == 1:
            z = np.asarray(args[0], dtype=np.float64)
            if slices is not None:
                z = _slice_nd_plane(z, slices)
            if _is_wcs_transform(transform):
                x, y, z = _reproject_wcs_2d_grid(self, None, None, z, transform)
            else:
                nrows, ncols = z.shape
                x = np.arange(ncols, dtype=np.float64)
                y = np.arange(nrows, dtype=np.float64)
        elif len(args) == 2:
            z = np.asarray(args[0], dtype=np.float64)
            if slices is not None:
                z = _slice_nd_plane(z, slices)
            if _is_wcs_transform(transform):
                x, y, z = _reproject_wcs_2d_grid(self, None, None, z, transform)
            else:
                nrows, ncols = z.shape
                x = np.arange(ncols, dtype=np.float64)
                y = np.arange(nrows, dtype=np.float64)
            if levels is None:
                levels = args[1]
        elif len(args) == 3:
            x = np.asarray(args[0], dtype=np.float64)
            y = np.asarray(args[1], dtype=np.float64)
            z = np.asarray(args[2], dtype=np.float64)
            if slices is not None:
                z = _slice_nd_plane(z, slices)
            if _is_wcs_transform(transform):
                x_1d = x[0, :] if x.ndim == 2 else x
                y_1d = y[:, 0] if y.ndim == 2 else y
                x, y, z = _reproject_wcs_2d_grid(self, x_1d, y_1d, z, transform)
        elif len(args) == 4:
            x = np.asarray(args[0], dtype=np.float64)
            y = np.asarray(args[1], dtype=np.float64)
            z = np.asarray(args[2], dtype=np.float64)
            if slices is not None:
                z = _slice_nd_plane(z, slices)
            if _is_wcs_transform(transform):
                x_1d = x[0, :] if x.ndim == 2 else x
                y_1d = y[:, 0] if y.ndim == 2 else y
                x, y, z = _reproject_wcs_2d_grid(self, x_1d, y_1d, z, transform)
            if levels is None:
                levels = args[3]
        else:
            raise TypeError(
                "contour/contourf() expects (Z,), (X, Y, Z), or (X, Y, Z, levels)"
            )

        # Convert cell-edge coordinates (ncols+1 / nrows+1) to cell centers for contour/contourf
        if z.ndim == 2:
            nrows, ncols = z.shape
            if x.ndim == 1 and x.size == ncols + 1:
                x = 0.5 * (x[:-1] + x[1:])
            elif x.ndim == 2 and x.shape == (nrows + 1, ncols + 1):
                x = 0.25 * (x[:-1, :-1] + x[:-1, 1:] + x[1:, :-1] + x[1:, 1:])
            if y.ndim == 1 and y.size == nrows + 1:
                y = 0.5 * (y[:-1] + y[1:])
            elif y.ndim == 2 and y.shape == (nrows + 1, ncols + 1):
                y = 0.25 * (y[:-1, :-1] + y[:-1, 1:] + y[1:, :-1] + y[1:, 1:])
            if autoformat and not _is_wcs_transform(transform):
                x_1d_c = x[0, :] if x.ndim == 2 else x
                y_1d_c = y[:, 0] if y.ndim == 2 else y
                self._maybe_auto_reverse(x_arr=x_1d_c, y_arr=y_1d_c)

        mappable = self._resolve_2d_style(
            z,
            cmap=cmap,
            colormap=colormap,
            cmap_kw=cmap_kw,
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
            default_discrete=filled,
        )
        if cbar_label is not None:
            mappable.cbar_label = cbar_label
        eff_levels = mappable.levels if mappable.levels is not None else levels
        x = np.ascontiguousarray(x, dtype=np.float64)
        y = np.ascontiguousarray(y, dtype=np.float64)
        z = np.ascontiguousarray(z, dtype=np.float64)
        self._last_contour_data = (x, y, z, eff_levels)
        self._handle.add_contour(
            self._id,
            x,
            y,
            z,
            levels=eff_levels,
            filled=filled,
            colormap=mappable.colormap,
            vmin=mappable.vmin,
            vmax=mappable.vmax,
            linewidth=float(linewidth),
            alpha=1.0 if alpha is None else float(alpha),
            label=label,
            zorder=zorder,
            extend=mappable.extend,
            linestyles=linestyles,
        )
        self.collections.append(mappable)
        self._maybe_add_guides(
            mappable,
            colorbar=colorbar,
            colorbar_kw=colorbar_kw,
            legend=legend,
            legend_kw=legend_kw,
        )
        return mappable

    def _resolve_monochrome_contour_cmap(
        self,
        color: str | None,
        colors: Any,
        linestyles: Any,
    ) -> str | None:
        raw = color if color is not None else colors
        if raw is None:
            return None
        if isinstance(raw, (list, tuple)):
            if len(raw) == 0:
                return None
            raw = raw[0]
        from .colors import parse_color_rgba, rgba_to_hex

        rgba = parse_color_rgba(str(raw))
        hex_col = rgba_to_hex(rgba, include_alpha=False)
        ls_tok = str(linestyles).strip().lower() if linestyles is not None else ""
        neg_dash = ls_tok not in ("solid", "-", "none")
        prefix = "__mono_dash_" if neg_dash else "__mono_solid_"
        name = f"{prefix}{hex_col.lstrip('#')}"
        lut = np.empty((2, 4), dtype=np.uint8)
        lut[:, 0] = int(round(rgba[0] * 255))
        lut[:, 1] = int(round(rgba[1] * 255))
        lut[:, 2] = int(round(rgba[2] * 255))
        lut[:, 3] = int(round(rgba[3] * 255))
        self._handle.register_colormap(name, lut)
        return name

    def contour(
        self,
        *args: Any,
        z: Any = None,
        data: Any = None,
        levels: Any = None,
        values: Any = None,
        discrete: bool | None = None,
        cmap: Any = None,
        colormap: Any = None,
        cmap_kw: dict[str, Any] | None = None,
        color: str | None = None,
        colors: Any = None,
        sequential: bool = False,
        cyclic: bool = False,
        diverging: bool | None = None,
        qualitative: bool = False,
        linestyles: Any = None,
        vmin: float | None = None,
        vmax: float | None = None,
        vcenter: float | None = None,
        norm: Any = None,
        norm_kw: dict[str, Any] | None = None,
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
        slices: Sequence[str | int] | None = None,
        transform: Any = None,
        alpha: float = 1.0,
        label: str | None = None,
        zorder: int | None = None,
        colorbar: Any = None,
        colorbar_kw: dict[str, Any] | None = None,
        legend: Any = None,
        legend_kw: dict[str, Any] | None = None,
        **extra_kwargs: Any,
    ) -> Mappable:
        """Draw isoline contours for a 2D scalar field.

        Parameters
        ----------
        *args : array-like
            ``(Z,)`` or ``(X, Y, Z)`` grid coordinates and 2D values.
        levels : int or sequence of float, optional
            Number of auto-chosen levels or explicit contour thresholds.
        cmap, color, linewidths, linestyles : Any, optional
            Line coloring, stroke widths, and dash styles.
        labels : bool, default False
            Draw inline numeric contour labels along isolines.

        Returns
        -------
        Mappable
            Color-mapped contour handle usable with ``colorbar(...)``.

        Example
        -------
        >>> fig, ax = plt.subplots()
        >>> ax.contour(X, Y, Z, levels=8, color="#222222", labels=True)
        """
        eff_args = list(args)
        if not eff_args and z is not None:
            eff_args = [z]
        if data is not None:
            eff_args = [data[a] if isinstance(a, str) else a for a in eff_args]
        auto_xlabel: str | None = None
        auto_ylabel: str | None = None
        auto_cbar_label_c: str | None = None
        if len(eff_args) in (1, 2) and _is_duck_xarray_dataarray(eff_args[0]):
            da0 = eff_args[0]
            dims0 = tuple(getattr(da0, "dims", ()))
            coords0 = getattr(da0, "coords", {})
            if autoformat:
                auto_cbar_label_c = _format_xarray_label(da0)
            if len(dims0) == 2:
                dim_y, dim_x = dims0[0], dims0[1]
                if autoformat:
                    auto_xlabel = (
                        _format_xarray_label(coords0[dim_x], fallback=str(dim_x))
                        if dim_x in coords0
                        else str(dim_x)
                    )
                    auto_ylabel = (
                        _format_xarray_label(coords0[dim_y], fallback=str(dim_y))
                        if dim_y in coords0
                        else str(dim_y)
                    )
                if dim_x in coords0 and dim_y in coords0:
                    cx = np.asarray(getattr(coords0[dim_x], "values", coords0[dim_x]))
                    cy = np.asarray(getattr(coords0[dim_y], "values", coords0[dim_y]))
                    if (
                        cx.ndim == 1
                        and cy.ndim == 1
                        and cx.dtype.kind in "iuf"
                        and cy.dtype.kind in "iuf"
                    ):
                        if len(eff_args) == 1:
                            eff_args = [cx, cy, da0.values]
                        else:
                            eff_args = [cx, cy, da0.values, eff_args[1]]
        elif len(eff_args) >= 3 and autoformat:
            if _is_duck_xarray_dataarray(eff_args[0]):
                auto_xlabel = _format_xarray_label(eff_args[0])
            if _is_duck_xarray_dataarray(eff_args[1]):
                auto_ylabel = _format_xarray_label(eff_args[1])
            if _is_duck_xarray_dataarray(eff_args[2]):
                auto_cbar_label_c = _format_xarray_label(eff_args[2])
        eff_args = [a.values if _is_duck_xarray_dataarray(a) else a for a in eff_args]
        if autoformat and (auto_xlabel is not None or auto_ylabel is not None):
            self._apply_autoformat_labels(auto_xlabel, auto_ylabel)

        eff_lw = (
            linewidth
            if linewidth is not None
            else (lw if lw is not None else linewidths)
        )
        eff_cmap = cmap if cmap is not None else colormap
        if eff_cmap is None and (color is not None or colors is not None):
            eff_cmap = self._resolve_monochrome_contour_cmap(color, colors, linestyles)
        if eff_cmap is None:
            if cyclic:
                eff_cmap = "twilight"
            elif diverging:
                eff_cmap = "RdBu"
            elif qualitative:
                eff_cmap = "tab10"
        # Emit UltraPlot-compatible UserWarning when explicit sequence levels override level-gen kwargs
        _is_explicit_seq_levels = levels is not None and not isinstance(
            levels, (int, float, np.number, bool)
        )
        if _is_explicit_seq_levels:
            _ignored = []
            if symmetric:
                _ignored.append("symmetric")
            if positive:
                _ignored.append("positive")
            if negative:
                _ignored.append("negative")
            if nozero:
                _ignored.append("nozero")
            if extra_kwargs.get("locator") is not None:
                _ignored.append("locator")
            if extra_kwargs.get("locator_kw") is not None:
                _ignored.append("locator_kw")
            if _ignored:
                import warnings as _warnings

                _warnings.warn(
                    f"Ignoring {', '.join(_ignored)} because explicit 'levels' were provided.",
                    UserWarning,
                    stacklevel=2,
                )
        eff_linestyles: list[str] | None = None
        if linestyles is not None:
            if isinstance(linestyles, str):
                eff_linestyles = [linestyles]
            elif isinstance(linestyles, Sequence):
                eff_linestyles = [str(item) for item in linestyles]
            else:
                eff_linestyles = [str(linestyles)]
        mappable = self._contour_impl(
            args=tuple(eff_args),
            filled=False,
            levels=levels,
            cmap=eff_cmap,
            colormap=None,
            cmap_kw=cmap_kw,
            vmin=vmin,
            vmax=vmax,
            vcenter=vcenter,
            norm=norm,
            norm_kw=norm_kw,
            values=values,
            discrete=discrete,
            robust=robust,
            symmetric=symmetric,
            positive=positive,
            negative=negative,
            nozero=nozero,
            extend=extend,
            linewidth=eff_lw,
            alpha=alpha,
            label=label,
            zorder=zorder,
            colorbar=colorbar,
            colorbar_kw=colorbar_kw,
            legend=legend,
            legend_kw=legend_kw,
            slices=slices,
            transform=transform,
            cbar_label=auto_cbar_label_c,
            autoformat=autoformat,
            linestyles=eff_linestyles,
        )
        if labels:
            self.clabel(mappable, **(dict(labels_kw) if labels_kw is not None else {}))
        return mappable

    def contourf(
        self,
        *args: Any,
        z: Any = None,
        data: Any = None,
        levels: Any = None,
        values: Any = None,
        discrete: bool | None = None,
        cmap: Any = None,
        colormap: Any = None,
        colors: Any = None,
        cmap_kw: dict[str, Any] | None = None,
        sequential: bool = False,
        cyclic: bool = False,
        diverging: bool | None = None,
        qualitative: bool = False,
        vmin: float | None = None,
        vmax: float | None = None,
        vcenter: float | None = None,
        norm: Any = None,
        norm_kw: dict[str, Any] | None = None,
        robust: bool | float | tuple[float, float] | None = None,
        symmetric: bool = False,
        positive: bool = False,
        negative: bool = False,
        nozero: bool = False,
        extend: str | None = None,
        globe: bool = False,
        edgecolor: str | None = None,
        ec: str | None = None,
        linewidth: float | None = None,
        lw: float | None = None,
        labels: bool = False,
        labels_kw: dict[str, Any] | None = None,
        inbounds: bool | None = None,
        autoformat: bool = True,
        slices: Sequence[str | int] | None = None,
        transform: Any = None,
        alpha: float = 1.0,
        label: str | None = None,
        zorder: int | None = None,
        colorbar: Any = None,
        colorbar_kw: dict[str, Any] | None = None,
        legend: Any = None,
        legend_kw: dict[str, Any] | None = None,
        **extra_kwargs: Any,
    ) -> Mappable:
        """Draw filled contour bands for a 2D scalar field.

        Parameters
        ----------
        *args : array-like
            ``(Z,)`` or ``(X, Y, Z)`` grid coordinates and 2D values.
        levels : int or sequence of float, optional
            Number of contour intervals or explicit monotonically increasing thresholds.
        cmap, vmin, vmax, norm : Any, optional
            Colormap and normalization (automatically uses discrete colorbar bands).
        extend : {"neither", "min", "max", "both"}, optional
            Shade values below/above the outermost contour levels.

        Returns
        -------
        Mappable
            Discrete contour handle usable with ``colorbar(...)``.

        Example
        -------
        >>> fig, ax = plt.subplots()
        >>> m = ax.contourf(X, Y, Z, levels=12, cmap="viridis"); fig.colorbar(m)
        """
        raw_args = list(args)
        if not raw_args and z is not None:
            raw_args = [z]
        if data is not None:
            raw_args = [data[a] if isinstance(a, str) else a for a in raw_args]
        auto_xlabel_f: str | None = None
        auto_ylabel_f: str | None = None
        auto_cbar_label_cf: str | None = None
        if len(raw_args) in (1, 2) and _is_duck_xarray_dataarray(raw_args[0]):
            da0 = raw_args[0]
            dims0 = tuple(getattr(da0, "dims", ()))
            coords0 = getattr(da0, "coords", {})
            if autoformat:
                auto_cbar_label_cf = _format_xarray_label(da0)
            if len(dims0) == 2:
                dim_y, dim_x = dims0[0], dims0[1]
                if autoformat:
                    auto_xlabel_f = (
                        _format_xarray_label(coords0[dim_x], fallback=str(dim_x))
                        if dim_x in coords0
                        else str(dim_x)
                    )
                    auto_ylabel_f = (
                        _format_xarray_label(coords0[dim_y], fallback=str(dim_y))
                        if dim_y in coords0
                        else str(dim_y)
                    )
                if dim_x in coords0 and dim_y in coords0:
                    cx = np.asarray(getattr(coords0[dim_x], "values", coords0[dim_x]))
                    cy = np.asarray(getattr(coords0[dim_y], "values", coords0[dim_y]))
                    if (
                        cx.ndim == 1
                        and cy.ndim == 1
                        and cx.dtype.kind in "iuf"
                        and cy.dtype.kind in "iuf"
                    ):
                        if len(raw_args) == 1:
                            raw_args = [cx, cy, da0.values]
                        else:
                            raw_args = [cx, cy, da0.values, raw_args[1]]
        elif len(raw_args) >= 3 and autoformat:
            if _is_duck_xarray_dataarray(raw_args[0]):
                auto_xlabel_f = _format_xarray_label(raw_args[0])
            if _is_duck_xarray_dataarray(raw_args[1]):
                auto_ylabel_f = _format_xarray_label(raw_args[1])
            if _is_duck_xarray_dataarray(raw_args[2]):
                auto_cbar_label_cf = _format_xarray_label(raw_args[2])
        raw_args = [a.values if _is_duck_xarray_dataarray(a) else a for a in raw_args]
        if autoformat and (auto_xlabel_f is not None or auto_ylabel_f is not None):
            self._apply_autoformat_labels(auto_xlabel_f, auto_ylabel_f)
        eff_args: tuple[Any, ...] = tuple(raw_args)
        if globe and len(eff_args) == 3:
            gx, gy, gz = _wrap_globe_grid(
                np.asarray(eff_args[0], dtype=np.float64),
                np.asarray(eff_args[1], dtype=np.float64),
                np.asarray(eff_args[2], dtype=np.float64),
            )
            eff_args = (gx, gy, gz)
        eff_cmap = cmap if cmap is not None else colormap
        if eff_cmap is None and colors is not None:
            eff_cmap = Colormap(
                [colors, colors] if isinstance(colors, str) else list(colors)
            )
        if eff_cmap is None:
            if cyclic:
                eff_cmap = "twilight"
            elif diverging:
                eff_cmap = "RdBu"
            elif qualitative:
                eff_cmap = "tab10"
        # Emit UltraPlot-compatible UserWarning when explicit sequence levels override level-gen kwargs
        _is_explicit_seq_levels = levels is not None and not isinstance(
            levels, (int, float, np.number, bool)
        )
        if _is_explicit_seq_levels:
            _ignored = []
            if symmetric:
                _ignored.append("symmetric")
            if positive:
                _ignored.append("positive")
            if negative:
                _ignored.append("negative")
            if nozero:
                _ignored.append("nozero")
            if extra_kwargs.get("locator") is not None:
                _ignored.append("locator")
            if extra_kwargs.get("locator_kw") is not None:
                _ignored.append("locator_kw")
            if _ignored:
                import warnings as _warnings

                _warnings.warn(
                    f"Ignoring {', '.join(_ignored)} because explicit 'levels' were provided.",
                    UserWarning,
                    stacklevel=2,
                )
        mappable = self._contour_impl(
            args=eff_args,
            filled=True,
            levels=levels,
            cmap=eff_cmap,
            colormap=None,
            cmap_kw=cmap_kw,
            vmin=vmin,
            vmax=vmax,
            vcenter=vcenter,
            norm=norm,
            norm_kw=norm_kw,
            values=values,
            discrete=discrete,
            robust=robust,
            symmetric=symmetric,
            positive=positive,
            negative=negative,
            nozero=nozero,
            extend=extend,
            linewidth=1.0,
            alpha=alpha,
            label=label,
            zorder=zorder,
            colorbar=colorbar,
            colorbar_kw=colorbar_kw,
            legend=legend,
            legend_kw=legend_kw,
            slices=slices,
            transform=transform,
            cbar_label=auto_cbar_label_cf,
            autoformat=autoformat,
        )
        eff_ec = edgecolor if edgecolor is not None else ec
        eff_lw = linewidth if linewidth is not None else lw
        if eff_ec is not None and str(eff_ec).strip().lower() != "none":
            saved_contour_data = self._last_contour_data
            edge_zorder = (int(zorder) + 1) if zorder is not None else None
            self.contour(
                *eff_args,
                levels=mappable.levels,
                color=eff_ec,
                linewidth=float(eff_lw) if eff_lw is not None else 0.8,
                linestyles="solid",
                slices=slices,
                transform=transform,
                alpha=alpha,
                zorder=edge_zorder,
            )
            self._last_mappable = mappable
            if saved_contour_data is not None:
                self._last_contour_data = saved_contour_data
        if labels:
            self.clabel(mappable, **(dict(labels_kw) if labels_kw is not None else {}))
        return mappable

    def quiver(
        self,
        *args: Any,
        color: str | None = None,
        c: Any = None,
        cmap: Any = None,
        colormap: Any = None,
        cmap_kw: dict[str, Any] | None = None,
        norm: Any = None,
        norm_kw: dict[str, Any] | None = None,
        levels: Any = None,
        values: Any = None,
        discrete: bool | None = None,
        vmin: float | None = None,
        vmax: float | None = None,
        vcenter: float | None = None,
        robust: bool | float | tuple[float, float] | None = None,
        symmetric: bool = False,
        positive: bool = False,
        negative: bool = False,
        nozero: bool = False,
        extend: str | None = None,
        scale: float | None = None,
        units: str | None = None,
        scale_units: str | None = None,
        angles: str | None = None,
        pivot: str | None = None,
        width: float | None = None,
        linewidth: float | None = None,
        lw: float | None = None,
        head_length: float = 4.0,
        headlength: float | None = None,
        head_width: float = 3.0,
        headwidth: float | None = None,
        alpha: float = 1.0,
        label: str | None = None,
        zorder: int | None = None,
        colorbar: Any = None,
        colorbar_kw: dict[str, Any] | None = None,
        legend: Any = None,
        legend_kw: dict[str, Any] | None = None,
    ) -> Mappable | Axes:
        """Plot a 2D vector field of arrows with optional magnitude/scalar color mapping.

        Parameters
        ----------
        *args : array-like
            ``(U, V)``, ``(U, V, C)``, ``(X, Y, U, V)``, or ``(X, Y, U, V, C)``.
        color, c, cmap : Any, optional
            Uniform arrow color or scalar array mapped via ``cmap``.
        scale, width, head_length, head_width : float, optional
            Arrow scaling and geometry controls.

        Returns
        -------
        Mappable or Axes
            ``Mappable`` when color-mapped, otherwise this ``Axes``.

        Example
        -------
        >>> fig, ax = plt.subplots()
        >>> ax.quiver(X, Y, U, V, cmap="plasma")
        """
        _ = (units, scale_units, angles, pivot)
        c_arr: Any = None
        if len(args) in (2, 3):
            u = np.asarray(args[0], dtype=np.float64)
            v = np.asarray(args[1], dtype=np.float64)
            if len(args) == 3:
                c_arr = args[2]
            if u.ndim == 2:
                nrows, ncols = u.shape
                x, y = np.meshgrid(
                    np.arange(ncols, dtype=np.float64),
                    np.arange(nrows, dtype=np.float64),
                )
            else:
                x = np.arange(u.size, dtype=np.float64)
                y = np.zeros_like(x)
        elif len(args) in (4, 5):
            x = np.asarray(args[0], dtype=np.float64)
            y = np.asarray(args[1], dtype=np.float64)
            u = np.asarray(args[2], dtype=np.float64)
            v = np.asarray(args[3], dtype=np.float64)
            if len(args) == 5:
                c_arr = args[4]
            if x.ndim == 1 and y.ndim == 1 and u.ndim == 2:
                if u.shape == (y.size, x.size):
                    x, y = np.meshgrid(x, y)
        else:
            raise TypeError(
                "quiver() expects (U, V), (U, V, C), (X, Y, U, V), or (X, Y, U, V, C)"
            )

        if c_arr is None and c is not None and not isinstance(c, str):
            c_arr = c

        eff_lw = linewidth if linewidth is not None else lw
        if eff_lw is None and width is not None:
            w_val = float(width)
            eff_lw = max(0.6, w_val * 300.0) if w_val <= 0.1 else w_val
        eff_hl = float(headlength) if headlength is not None else float(head_length)
        eff_hw = float(headwidth) if headwidth is not None else float(head_width)

        if c_arr is not None:
            raw_cmap = cmap if cmap is not None else colormap
            c_np = np.asarray(c_arr, dtype=np.float64).ravel()
            mappable = self._resolve_2d_style(
                c_np,
                cmap=raw_cmap,
                cmap_kw=cmap_kw,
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

            if isinstance(raw_cmap, Colormap):
                cm_obj = Colormap(raw_cmap, **(cmap_kw or {})) if cmap_kw else raw_cmap
            elif isinstance(raw_cmap, (list, tuple)):
                cm_obj = Colormap(raw_cmap, **(cmap_kw or {}))
            elif isinstance(raw_cmap, str):
                custom = _lookup_custom_cmap(raw_cmap.strip())
                if custom is not None:
                    cm_obj = Colormap(custom, **(cmap_kw or {})) if cmap_kw else custom
                else:
                    cm_obj = Colormap(mappable.colormap, **(cmap_kw or {}))
            else:
                cm_obj = Colormap(mappable.colormap)

            x_flat = np.asarray(x, dtype=np.float64).ravel()
            y_flat = np.asarray(y, dtype=np.float64).ravel()
            u_flat = np.asarray(u, dtype=np.float64).ravel()
            v_flat = np.asarray(v, dtype=np.float64).ravel()
            if c_np.size != x_flat.size:
                raise ValueError(
                    f"quiver() C length ({c_np.size}) != arrow count ({x_flat.size})"
                )

            if mappable.norm is not None and callable(mappable.norm):
                t_vals = np.asarray(mappable.norm(c_np), dtype=np.float64)
            else:
                span = mappable.vmax - mappable.vmin
                t_vals = (
                    (c_np - mappable.vmin) / span
                    if span > 0.0
                    else np.full(c_np.shape, 0.5, dtype=np.float64)
                )
            t_vals = np.clip(np.where(np.isfinite(t_vals), t_vals, 0.5), 0.0, 1.0)

            n_bins = (
                max(2, len(mappable.levels) - 1)
                if mappable.levels is not None and len(mappable.levels) >= 2
                else 32
            )
            bin_ids = np.clip(
                np.floor(t_vals * (n_bins - 1e-9)).astype(int), 0, n_bins - 1
            )

            eff_scale = scale
            if eff_scale is None and x_flat.size > 0:
                mags = np.hypot(u_flat, v_flat)
                finite_mags = mags[np.isfinite(mags)]
                max_mag = float(np.max(finite_mags)) if finite_mags.size > 0 else 0.0
                if max_mag > 0.0:
                    x_fin = x_flat[np.isfinite(x_flat)]
                    y_fin = y_flat[np.isfinite(y_flat)]
                    x_span = (
                        float(np.max(x_fin) - np.min(x_fin)) if x_fin.size > 1 else 1.0
                    )
                    y_span = (
                        float(np.max(y_fin) - np.min(y_fin)) if y_fin.size > 1 else 1.0
                    )
                    ref_span = max(x_span, y_span, 1.0)
                    grid_step = ref_span / max(1.0, math.sqrt(float(x_flat.size)) - 1.0)
                    eff_scale = (0.8 * grid_step) / max_mag

            first_bin = True
            for b in range(n_bins):
                mask = bin_ids == b
                if not np.any(mask):
                    continue
                t_rep = (b + 0.5) / n_bins if n_bins > 1 else 0.5
                if n_bins > 1 and mappable.levels is None:
                    t_rep = b / float(n_bins - 1)
                hex_col = cm_obj.sample(t_rep)
                self._handle.add_quiver(
                    self._id,
                    x_flat[mask],
                    y_flat[mask],
                    u_flat[mask],
                    v_flat[mask],
                    color=hex_col,
                    scale=eff_scale,
                    linewidth=eff_lw,
                    head_length=eff_hl,
                    head_width=eff_hw,
                    alpha=float(alpha),
                    label=label if first_bin else None,
                    zorder=zorder,
                )
                first_bin = False

            self._maybe_add_guides(
                mappable,
                colorbar=colorbar,
                colorbar_kw=colorbar_kw,
                legend=legend,
                legend_kw=legend_kw,
            )
            return mappable

        self._handle.add_quiver(
            self._id,
            x,
            y,
            u,
            v,
            color=color if color is not None else (c if isinstance(c, str) else None),
            scale=scale,
            linewidth=eff_lw,
            head_length=eff_hl,
            head_width=eff_hw,
            alpha=float(alpha),
            label=label,
            zorder=zorder,
        )
        self._maybe_add_guides(
            None,
            colorbar=colorbar,
            colorbar_kw=colorbar_kw,
            legend=legend,
            legend_kw=legend_kw,
        )
        return self

    @staticmethod
    def _resolve_datashade_mappable_style(
        eff_norm: Any,
        eff_how: str,
        base_cmap: str,
        rust_cmap: str,
        cbar_log_scale: bool,
    ) -> tuple[str, Any]:
        """Choose `(colormap, norm)` for a scalar datashade Mappable without double-warping."""
        how_l = str(eff_how).strip().lower()
        if eff_norm is not None and how_l != "eq_hist":
            if rust_cmap.startswith("__datashade_") and not cbar_log_scale:
                # Rust produced a warped LUT (e.g. uniform span or non-positive log fallback)
                return (rust_cmap, None)
            if cbar_log_scale and not rust_cmap.startswith("__datashade_"):
                return (base_cmap, eff_norm)
            if how_l == "linear" or how_l.startswith("power"):
                return (base_cmap, eff_norm)
            return (rust_cmap, None)
        if cbar_log_scale:
            return (rust_cmap, _resolve_norm("log"))
        return (rust_cmap, None)

    def _refresh_datashade_layers(self) -> None:
        """Re-aggregate registered datashade layers in place and sync bound colorbars."""
        if not self._datashade_layers:
            return
        protected = (
            self._figure._collect_live_datashade_colormaps()
            if self._figure is not None
            else None
        )
        for layer in self._datashade_layers:
            if layer["mode"] == "categorical":
                _cmin, _cmax, total_binned, res_cmap, _, _ = (
                    self._handle.add_datashade_categorical(
                        self._id,
                        layer["x"],
                        layer["y"],
                        layer["codes"],
                        layer["rgba_colors"],
                        nx=layer["nx"],
                        ny=layer["ny"],
                        x_range=layer["x_range"],
                        y_range=layer["y_range"],
                        how=layer["how"],
                        spread_px=layer["spread"],
                        dynspread=layer["dynspread"],
                        alpha=layer["alpha"],
                        min_alpha=layer["min_alpha"],
                        zorder=layer["zorder"],
                        label=layer["label"],
                        replace_idx=layer["series_index"],
                        protected_colormaps=protected,
                    )
                )
                m = layer["mappable"]
                m.colormap = res_cmap
                m.total_binned = int(total_binned)
                m._sync_bound_colorbars()
            else:
                fn = (
                    self._handle.add_datashade_lines
                    if layer["mode"] == "lines"
                    else self._handle.add_datashade_points
                )
                res_vmin, res_vmax, total_binned, res_cmap, _, cbar_log_scale = fn(
                    self._id,
                    layer["x"],
                    layer["y"],
                    values=layer["values"],
                    nx=layer["nx"],
                    ny=layer["ny"],
                    x_range=layer["x_range"],
                    y_range=layer["y_range"],
                    vmin=layer["vmin"],
                    vmax=layer["vmax"],
                    agg=layer["agg"],
                    how=layer["how"],
                    cmap=layer["cmap"],
                    spread_px=layer["spread"],
                    dynspread=layer["dynspread"],
                    alpha=layer["alpha"],
                    min_alpha=layer["min_alpha"],
                    zorder=layer["zorder"],
                    label=layer["label"],
                    replace_idx=layer["series_index"],
                    protected_colormaps=protected,
                )
                m = layer["mappable"]
                m_cmap, m_norm = self._resolve_datashade_mappable_style(
                    layer["eff_norm"],
                    layer["how"],
                    layer["cmap"],
                    res_cmap,
                    bool(cbar_log_scale),
                )
                m.vmin = float(res_vmin)
                m.vmax = float(res_vmax)
                m.colormap = m_cmap
                m.norm = m_norm
                m.total_binned = int(total_binned)
                m._sync_bound_colorbars()
        keep = (
            self._figure._collect_live_datashade_colormaps()
            if self._figure is not None
            else None
        )
        self._handle.prune_datashade_colormaps(keep_colormaps=keep)

    def datashade(
        self,
        x: Any,
        y: Any,
        *,
        values: Any = None,
        categories: Any = None,
        color_key: Any = None,
        kind: str = "points",
        agg: str = "count",
        how: str | None = None,
        cmap: Any = "viridis",
        nx: int | None = None,
        ny: int | None = None,
        bins: int | tuple[int, int] | None = None,
        resolution: int | tuple[int, int] | None = None,
        xlim: tuple[float, float] | None = None,
        ylim: tuple[float, float] | None = None,
        vmin: float | None = None,
        vmax: float | None = None,
        norm: Any = None,
        spread: int = 0,
        dynspread: bool = False,
        alpha: float = 1.0,
        min_alpha: float = 0.15,
        colorbar: Any = None,
        colorbar_kw: dict[str, Any] | None = None,
        legend: Any = None,
        legend_kw: dict[str, Any] | None = None,
        zorder: int | None = None,
        label: str | None = None,
    ) -> Mappable:
        """Aggregate and shade millions of 2D points, polylines, or categories in pure Rust.

        Bins ``(x, y)`` onto an ``nx × ny`` raster grid in a single zero-copy Rust pass,
        applies a perceptual transfer function (``eq_hist``, ``log``, ``cbrt``, ``linear``,
        or ``power``), optionally dilates sparse pixels (``spread`` / ``dynspread``), and
        attaches a transparent-background RGBA raster layer compatible with SVG, PDF, CPU
        PNG, WGPU, Typst, and HTML backends.

        Parameters
        ----------
        x, y : 1D array-like
            Coordinates of points or polyline vertices (``NaN``/``Inf`` breaks polylines
            and is skipped for points). Contiguous ``float64`` NumPy arrays are borrowed
            zero-copy by Rust.
        values : 1D array-like, optional
            Per-point scalar values required when ``agg`` is ``"sum"``, ``"mean"``,
            ``"min"``, ``"max"``, or ``"std"``.
        categories : 1D array-like, optional
            Per-point integer or label categories for categorical color compositing.
        color_key : dict or sequence of colors, optional
            Mapping ``{category_label: color}`` or palette sequence used with ``categories``.
        kind : {"points", "lines"}, default "points"
            Rasterize discrete points (``"points"``) or connected polylines (``"lines"``).
        agg : {"count", "sum", "mean", "min", "max", "std", "any"}, default "count"
            Per-pixel aggregation operator.
        how : {"eq_hist", "log", "cbrt", "linear", "sqrt", "power(<gamma>)"}, optional
            Transfer function applied prior to colormapping (defaults to ``"eq_hist"``,
            or inferred from ``norm`` when ``norm`` is supplied).
        cmap : str or Colormap, default "viridis"
            Colormap applied to aggregated intensities.
        nx, ny : int, optional
            Raster width and height in pixels (defaults to ``600 × 400``).
        bins, resolution : int or tuple of (int, int), optional
            Convenience aliases for ``(nx, ny)``.
        xlim, ylim : tuple of (float, float), optional
            Explicit binning bounds. When omitted, honors axes limits (including changes
            applied after plotting) or auto-computes bounds from finite data.
        vmin, vmax : float, optional
            Explicit color-scale lower and upper bounds.
        norm : str or Norm, optional
            Color normalization (e.g. ``"log"``, ``"linear"``, ``LogNorm``, ``PowerNorm``).
        spread : int, default 0
            Fixed circular dilation radius in pixels.
        dynspread : bool, default False
            Automatically choose a small spread radius when pixels are sparse.
        alpha : float, default 1.0
            Global opacity in ``[0, 1]``. Empty cells are always 100% transparent.
        min_alpha : float, default 0.15
            Minimum opacity for non-empty pixels in ``[0, 1]``.
        colorbar : bool or str, optional
            Attach a colorbar (e.g. ``True``, ``"r"``, ``"b"``).
        colorbar_kw : dict, optional
            Extra keyword arguments forwarded to :meth:`colorbar`.
        legend : bool or str, optional
            Attach an axes legend when ``label`` is provided.
        legend_kw : dict, optional
            Extra keyword arguments forwarded to :meth:`legend`.
        zorder : int, optional
            Drawing layer order (default ``1``).
        label : str, optional
            Optional series label.

        Returns
        -------
        Mappable
            Color-mapped handle carrying ``vmin``, ``vmax``, ``colormap``, and
            ``total_binned``, directly usable with ``fig.colorbar(m)`` or ``ax.colorbar(m)``.

        Example
        -------
        >>> import numpy as np
        >>> import plotato as plt
        >>> rng = np.random.default_rng(42)
        >>> fig, ax = plt.subplots()
        >>> m = ax.datashade(rng.standard_normal(50_000), rng.standard_normal(50_000), cmap="fire", colorbar="r")
        """

        def _prep_1d(arr: Any) -> Any:
            if isinstance(arr, np.ndarray):
                if arr.ndim == 1:
                    return arr
                return arr.ravel()
            return np.asarray(arr, dtype=np.float64).ravel()

        def _resolve_res(
            nx_v: int | None,
            ny_v: int | None,
            bins_v: Any,
            res_v: Any,
        ) -> tuple[int, int]:
            if bins_v is not None and res_v is not None:
                raise ValueError("specify at most one of 'bins' or 'resolution'")
            alias = bins_v if bins_v is not None else res_v
            ax_nx, ax_ny = nx_v, ny_v
            if alias is not None:
                if isinstance(alias, (int, np.integer)) and not isinstance(alias, bool):
                    alias_nx = alias_ny = int(alias)
                elif isinstance(alias, (tuple, list, np.ndarray)) and len(alias) == 2:
                    alias_nx, alias_ny = int(alias[0]), int(alias[1])
                else:
                    raise ValueError(
                        f"bins/resolution must be an int or 2-tuple (nx, ny), got {alias!r}"
                    )
                if ax_nx is None:
                    ax_nx = alias_nx
                if ax_ny is None:
                    ax_ny = alias_ny
            return (
                600 if ax_nx is None else int(ax_nx),
                400 if ax_ny is None else int(ax_ny),
            )

        kind_norm = str(kind).strip().lower()
        if kind_norm not in ("points", "point", "scatter", "lines", "line", "polyline"):
            raise ValueError(
                f"datashade() kind must be 'points' or 'lines', got {kind!r}"
            )
        agg_norm = str(agg).strip().lower()
        if agg_norm not in (
            "count",
            "sum",
            "mean",
            "avg",
            "min",
            "max",
            "std",
            "stddev",
            "any",
        ):
            raise ValueError(
                f"unknown datashade agg {agg!r}; expected one of: count, sum, mean, min, max, std, any"
            )

        x_in = _prep_1d(x)
        y_in = _prep_1d(y)
        v_in = None if values is None else _prep_1d(values)

        eff_nx, eff_ny = _resolve_res(nx, ny, bins, resolution)
        eff_xrange = (float(xlim[0]), float(xlim[1])) if xlim is not None else None
        eff_yrange = (float(ylim[0]), float(ylim[1])) if ylim is not None else None
        eff_zorder = (
            round(float(zorder))
            if zorder is not None and not isinstance(zorder, bool)
            else None
        )
        eff_spread = int(spread)
        if eff_spread < 0:
            raise ValueError(f"spread must be >= 0, got {spread}")

        eff_norm: Any = None
        eff_vmin: float | None = float(vmin) if vmin is not None else None
        eff_vmax: float | None = float(vmax) if vmax is not None else None
        eff_how = how
        if norm is not None:
            eff_norm = _resolve_norm(norm) if isinstance(norm, str) else norm
            if eff_vmin is None and getattr(eff_norm, "vmin", None) is not None:
                eff_vmin = float(eff_norm.vmin)
            if eff_vmax is None and getattr(eff_norm, "vmax", None) is not None:
                eff_vmax = float(eff_norm.vmax)
            if eff_how is None:
                norm_cls = type(eff_norm).__name__.lower()
                norm_kind = str(getattr(eff_norm, "kind", "")).lower()
                if "log" in norm_cls or norm_kind == "log":
                    eff_how = "log"
                elif "power" in norm_cls or norm_kind == "power":
                    gamma_val = float(getattr(eff_norm, "gamma", 0.5))
                    eff_how = f"power({gamma_val})"
                else:
                    eff_how = "linear"
        if eff_how is None:
            eff_how = "eq_hist"

        if categories is not None:
            if kind_norm in ("lines", "line", "polyline"):
                raise ValueError("categorical datashade only supports kind='points'")
            if v_in is not None:
                raise ValueError(
                    "datashade() cannot combine 'categories' with 'values'"
                )
            cat_arr = np.asarray(categories).ravel()
            if cat_arr.shape[0] != x_in.shape[0]:
                raise ValueError(
                    f"datashade categories length ({cat_arr.shape[0]}) != x length ({x_in.shape[0]})"
                )

            def _validate_u32_ints(arr: np.ndarray) -> np.ndarray:
                if arr.size == 0:
                    return np.empty(0, dtype=np.uint32)
                if arr.dtype == np.dtype("O"):
                    out_u32 = np.empty(arr.shape[0], dtype=np.uint32)
                    for i_c, val in enumerate(arr.tolist()):
                        if isinstance(val, bool) or not isinstance(
                            val, (int, np.integer)
                        ):
                            raise TypeError(
                                f"category value {val!r} is not a non-negative integer"
                            )
                        iv = int(val)
                        if iv < 0 or iv > 0xFFFFFFFF:
                            raise ValueError(
                                f"integer category {iv} out of uint32 range [0, 4294967295]"
                            )
                        out_u32[i_c] = iv
                    return out_u32
                if arr.dtype.kind == "i":
                    min_v = int(np.min(arr))
                    max_v = int(np.max(arr))
                    if min_v < 0:
                        raise ValueError(
                            f"integer categories must be non-negative, got {min_v}"
                        )
                    if max_v > 0xFFFFFFFF:
                        raise ValueError(
                            f"integer category {max_v} out of uint32 range [0, 4294967295]"
                        )
                    return np.ascontiguousarray(arr, dtype=np.uint32)
                if arr.dtype.kind == "u":
                    max_v = int(np.max(arr))
                    if max_v > 0xFFFFFFFF:
                        raise ValueError(
                            f"integer category {max_v} out of uint32 range [0, 4294967295]"
                        )
                    return np.ascontiguousarray(arr, dtype=np.uint32)
                raise ValueError(f"expected integer categories, got dtype {arr.dtype}")

            if isinstance(color_key, Mapping):
                key_order = list(color_key.keys())
                key_to_idx = {k: idx for idx, k in enumerate(key_order)}
                if cat_arr.dtype.kind in ("i", "u") and all(
                    isinstance(k, (int, np.integer)) and not isinstance(k, bool)
                    for k in key_order
                ):
                    codes_checked = _validate_u32_ints(cat_arr)
                    max_k = max((int(k) for k in key_order), default=-1)
                    if (
                        max_k >= 0
                        and max_k < 4096
                        and {int(k) for k in key_order} == set(range(max_k + 1))
                    ):
                        if (
                            codes_checked.size > 0
                            and int(np.max(codes_checked)) > max_k
                        ):
                            raise ValueError(
                                f"category {int(np.max(codes_checked))} missing from color_key"
                            )
                        codes = codes_checked
                        color_specs = [color_key[i] for i in range(max_k + 1)]
                    else:
                        codes = np.empty(cat_arr.shape[0], dtype=np.uint32)
                        for idx_i, val in enumerate(cat_arr.tolist()):
                            if val not in key_to_idx:
                                raise ValueError(
                                    f"category {val!r} missing from color_key"
                                )
                            codes[idx_i] = key_to_idx[val]
                        color_specs = [color_key[k] for k in key_order]
                else:
                    codes = np.empty(cat_arr.shape[0], dtype=np.uint32)
                    for idx_i, val in enumerate(cat_arr.tolist()):
                        if val not in key_to_idx:
                            raise ValueError(f"category {val!r} missing from color_key")
                        codes[idx_i] = key_to_idx[val]
                    color_specs = [color_key[k] for k in key_order]
            elif cat_arr.dtype.kind in ("i", "u") or (
                cat_arr.dtype == np.dtype("O")
                and cat_arr.size > 0
                and all(
                    isinstance(v, (int, np.integer)) and not isinstance(v, bool)
                    for v in cat_arr.tolist()
                )
            ):
                codes = _validate_u32_ints(cat_arr)
                if color_key is not None:
                    color_specs = list(color_key)
                    if codes.size > 0 and int(np.max(codes)) >= len(color_specs):
                        raise ValueError(
                            f"category index {int(np.max(codes))} out of bounds for color_key of length {len(color_specs)}"
                        )
                else:
                    if codes.size > 0 and int(np.max(codes)) >= 4096:
                        uniq_ids, inv_ids = np.unique(codes, return_inverse=True)
                        codes = np.ascontiguousarray(inv_ids, dtype=np.uint32)
                        n_cats = int(uniq_ids.size)
                    else:
                        n_cats = int(np.max(codes)) + 1 if codes.size > 0 else 0
                    cyc = Cycle(rc["cycle"])
                    color_specs = [cyc.color_at(i) for i in range(max(n_cats, 1))]
            else:
                unique_vals, inv = np.unique(cat_arr, return_inverse=True)
                codes = np.ascontiguousarray(inv, dtype=np.uint32)
                n_cats = int(unique_vals.size)
                if color_key is not None:
                    color_specs = list(color_key)
                    if n_cats > len(color_specs):
                        raise ValueError(
                            f"color_key length ({len(color_specs)}) is smaller than unique categories ({n_cats})"
                        )
                else:
                    cyc = Cycle(rc["cycle"])
                    color_specs = [cyc.color_at(i) for i in range(max(n_cats, 1))]

            rgba_colors: list[tuple[int, int, int, int]] = []
            for spec in color_specs:
                r, g, b, a = parse_color_rgba(spec)
                rgba_colors.append(
                    (
                        round(r * 255.0),
                        round(g * 255.0),
                        round(b * 255.0),
                        round(a * 255.0),
                    )
                )

            _cmin, _cmax, total_binned, cat_cmap, series_idx, _ = (
                self._handle.add_datashade_categorical(
                    self._id,
                    x_in,
                    y_in,
                    codes,
                    rgba_colors,
                    nx=eff_nx,
                    ny=eff_ny,
                    x_range=eff_xrange,
                    y_range=eff_yrange,
                    how=str(eff_how),
                    spread_px=eff_spread,
                    dynspread=bool(dynspread),
                    alpha=float(alpha),
                    min_alpha=float(min_alpha),
                    zorder=eff_zorder,
                    label=label,
                )
            )
            n_pal = max(len(rgba_colors), 1)
            mappable = Mappable(
                cat_cmap,
                0.0,
                float(n_pal),
                self._id,
                levels=[float(i) for i in range(n_pal + 1)],
            )
            mappable.total_binned = int(total_binned)
            self._datashade_layers.append(
                {
                    "mode": "categorical",
                    "x": x_in,
                    "y": y_in,
                    "codes": codes,
                    "rgba_colors": rgba_colors,
                    "nx": eff_nx,
                    "ny": eff_ny,
                    "x_range": eff_xrange,
                    "y_range": eff_yrange,
                    "how": str(eff_how),
                    "spread": eff_spread,
                    "dynspread": bool(dynspread),
                    "alpha": float(alpha),
                    "min_alpha": float(min_alpha),
                    "zorder": eff_zorder,
                    "label": label,
                    "series_index": int(series_idx),
                    "mappable": mappable,
                }
            )
            if self._figure is not None and hasattr(self._figure, "_datashade_axes"):
                self._figure._datashade_axes[self._id] = self
            self._last_mappable = mappable
            self._maybe_add_guides(
                mappable,
                colorbar=colorbar,
                colorbar_kw=colorbar_kw,
                legend=legend,
                legend_kw=legend_kw,
            )
            return mappable

        resolved_cmap = self._register_cmap(cmap)
        if kind_norm in ("points", "point", "scatter"):
            res_vmin, res_vmax, total_binned, cbar_cmap, series_idx, cbar_log_scale = (
                self._handle.add_datashade_points(
                    self._id,
                    x_in,
                    y_in,
                    values=v_in,
                    nx=eff_nx,
                    ny=eff_ny,
                    x_range=eff_xrange,
                    y_range=eff_yrange,
                    vmin=eff_vmin,
                    vmax=eff_vmax,
                    agg=agg_norm,
                    how=str(eff_how),
                    cmap=resolved_cmap,
                    spread_px=eff_spread,
                    dynspread=bool(dynspread),
                    alpha=float(alpha),
                    min_alpha=float(min_alpha),
                    zorder=eff_zorder,
                    label=label,
                )
            )
            mode_tag = "points"
        else:
            res_vmin, res_vmax, total_binned, cbar_cmap, series_idx, cbar_log_scale = (
                self._handle.add_datashade_lines(
                    self._id,
                    x_in,
                    y_in,
                    values=v_in,
                    nx=eff_nx,
                    ny=eff_ny,
                    x_range=eff_xrange,
                    y_range=eff_yrange,
                    vmin=eff_vmin,
                    vmax=eff_vmax,
                    agg=agg_norm,
                    how=str(eff_how),
                    cmap=resolved_cmap,
                    spread_px=eff_spread,
                    dynspread=bool(dynspread),
                    alpha=float(alpha),
                    min_alpha=float(min_alpha),
                    zorder=eff_zorder,
                    label=label,
                )
            )
            mode_tag = "lines"

        m_cmap, m_norm = self._resolve_datashade_mappable_style(
            eff_norm,
            str(eff_how),
            resolved_cmap,
            cbar_cmap,
            bool(cbar_log_scale),
        )
        mappable = Mappable(m_cmap, res_vmin, res_vmax, self._id, norm=m_norm)
        mappable.total_binned = int(total_binned)
        self._datashade_layers.append(
            {
                "mode": mode_tag,
                "x": x_in,
                "y": y_in,
                "values": v_in,
                "nx": eff_nx,
                "ny": eff_ny,
                "x_range": eff_xrange,
                "y_range": eff_yrange,
                "vmin": eff_vmin,
                "vmax": eff_vmax,
                "eff_norm": eff_norm,
                "agg": agg_norm,
                "how": str(eff_how),
                "cmap": resolved_cmap,
                "spread": eff_spread,
                "dynspread": bool(dynspread),
                "alpha": float(alpha),
                "min_alpha": float(min_alpha),
                "zorder": eff_zorder,
                "label": label,
                "series_index": int(series_idx),
                "mappable": mappable,
            }
        )
        if self._figure is not None and hasattr(self._figure, "_datashade_axes"):
            self._figure._datashade_axes[self._id] = self
        self._last_mappable = mappable
        self._maybe_add_guides(
            mappable,
            colorbar=colorbar,
            colorbar_kw=colorbar_kw,
            legend=legend,
            legend_kw=legend_kw,
        )
        return mappable

    def hexbin(
        self,
        x: Any = None,
        y: Any = None,
        *,
        data: Any = None,
        gridsize: int = 20,
        cmap: Any = None,
        colormap: Any = None,
        cmap_kw: dict[str, Any] | None = None,
        vmin: float | None = None,
        vmax: float | None = None,
        vcenter: float | None = None,
        norm: Any = None,
        norm_kw: dict[str, Any] | None = None,
        levels: Any = None,
        values: Any = None,
        discrete: bool | None = None,
        robust: bool | float | tuple[float, float] | None = None,
        symmetric: bool = False,
        positive: bool = False,
        negative: bool = False,
        nozero: bool = False,
        extend: str | None = None,
        alpha: float | None = 1.0,
        label: str | None = None,
        zorder: int | None = None,
        colorbar: Any = None,
        colorbar_kw: dict[str, Any] | None = None,
        legend: Any = None,
        legend_kw: dict[str, Any] | None = None,
        locator: Any = None,
        locator_kw: dict[str, Any] | None = None,
        **extra_kwargs: Any,
    ) -> Mappable:
        """Draw a 2D hexagonal binning density plot and return a `Mappable`."""
        _is_explicit_seq_levels = levels is not None and not isinstance(
            levels, (int, float, np.number, bool)
        )
        if _is_explicit_seq_levels and any(
            v is not None and v is not False
            for v in (symmetric, positive, negative, nozero, locator, locator_kw)
        ):
            import warnings as _warnings

            _warnings.warn(
                "Ignoring level-generation arguments because explicit 'levels' were provided.",
                UserWarning,
                stacklevel=2,
            )
        gx, gy = extract_xy(data=data, x=x, y=y)
        if gx is None or gy is None:
            raise ValueError("hexbin() requires x and y data")
        x_num, x_cats, x_dt = to_numeric_or_categorical(gx)
        y_num, y_cats, y_dt = to_numeric_or_categorical(gy)
        self._apply_auto_axis_types(x_cats, y_cats, x_dt, y_dt)

        raw_cmap = cmap if cmap is not None else colormap
        resolved_cmap = self._register_cmap(raw_cmap, cmap_kw=cmap_kw)
        eff_norm: Any = norm
        if eff_norm is not None and norm_kw:
            eff_norm = _resolve_norm(eff_norm, **norm_kw)
        elif isinstance(eff_norm, str):
            eff_norm = _resolve_norm(eff_norm)
        vmin, vmax = self._apply_norm_and_bounds(eff_norm, vmin, vmax)
        eff_vmin, eff_vmax = self._handle.add_hexbin(
            self._id,
            x_num,
            y_num,
            gridsize=int(gridsize),
            colormap=resolved_cmap,
            vmin=vmin,
            vmax=vmax,
            norm=_unwrap_plotato_spec(eff_norm) if eff_norm is not None else None,
            alpha=1.0 if alpha is None else float(alpha),
            label=label,
            zorder=zorder,
        )
        mappable = self._resolve_2d_style(
            np.array([eff_vmin, eff_vmax], dtype=np.float64),
            cmap=resolved_cmap,
            norm=eff_norm,
            levels=levels,
            values_centers=values,
            discrete=discrete,
            vmin=vmin if vmin is not None else eff_vmin,
            vmax=vmax if vmax is not None else eff_vmax,
            vcenter=vcenter,
            robust=robust,
            symmetric=symmetric,
            positive=positive,
            negative=negative,
            nozero=nozero,
            extend=extend,
            default_discrete=False,
        )
        self._maybe_add_guides(
            mappable,
            colorbar=colorbar,
            colorbar_kw=colorbar_kw,
            legend=legend,
            legend_kw=legend_kw,
        )
        return mappable

    def stem(
        self,
        *args: Any,
        data: Any = None,
        x: Any = None,
        y: Any = None,
        bottom: float = 0.0,
        baseline: float | None = None,
        linefmt: str | None = None,
        markerfmt: str | None = None,
        line_color: str | None = None,
        marker_color: str | None = None,
        color: str | None = None,
        linewidth: float | None = None,
        lw: float | None = None,
        markersize: float | None = None,
        ms: float | None = None,
        alpha: float = 1.0,
        label: str | None = None,
        zorder: int | None = None,
    ) -> Axes:
        """Draw a discrete stem plot connecting points vertically to a baseline.

        Parameters
        ----------
        *args : array-like
            ``(y,)`` or ``(x, y)`` coordinates (or use ``data=``, ``x=``, ``y=``).
        bottom : float, default 0.0
            Y-coordinate of the horizontal baseline.
        color, line_color, marker_color : str, optional
            Stem and marker stroke colors.
        label : str, optional
            Legend entry label.

        Returns
        -------
        Axes
            This axes for chaining.

        Example
        -------
        >>> fig, ax = plt.subplots()
        >>> ax.stem([0, 1, 2, 3], [1.0, -0.5, 0.8, 0.2], bottom=0.0)
        """
        if len(args) == 1:
            y = args[0]
        elif len(args) == 2:
            x, y = args[0], args[1]
        elif len(args) > 2:
            raise TypeError(
                f"stem() expected at most 2 positional arguments, got {len(args)}"
            )

        gx, gy = extract_xy(data=data, x=x, y=y)
        if gy is None:
            raise ValueError("stem() requires y data")
        if gx is None:
            gx = np.arange(len(gy), dtype=np.float64)
        x_num, x_cats, x_dt = to_numeric_or_categorical(gx)
        y_num, y_cats, y_dt = to_numeric_or_categorical(gy)
        self._apply_auto_axis_types(x_cats, y_cats, x_dt, y_dt)

        lfmt_col = _parse_mpl_fmt(linefmt)[0] if linefmt else None
        mfmt_col = _parse_mpl_fmt(markerfmt)[0] if markerfmt else None
        lc = (
            line_color
            if line_color is not None
            else (color if color is not None else lfmt_col)
        )
        mc = marker_color if marker_color is not None else mfmt_col
        base_val = float(baseline) if baseline is not None else float(bottom)

        self._handle.add_stem(
            self._id,
            x_num,
            y_num,
            baseline=base_val,
            line_color=lc,
            marker_color=mc,
            linewidth=linewidth if linewidth is not None else lw,
            markersize=markersize if markersize is not None else ms,
            alpha=float(alpha),
            label=label,
            zorder=zorder,
        )
        return self

    def stemx(
        self,
        y: Any,
        x: Any = None,
        *,
        bottom: float = 0.0,
        baseline: float | None = None,
        color: str | None = None,
        line_color: str | None = None,
        linecolor: str | None = None,
        marker_color: str | None = None,
        marker: str = "o",
        linewidth: float | None = None,
        lw: float | None = None,
        markersize: float | None = None,
        ms: float | None = None,
        alpha: float = 1.0,
        label: str | None = None,
    ) -> Axes:
        """Draw horizontal discrete stems using `hlines` and `scatter`."""
        if x is None:
            x_arr = np.asarray(y, dtype=np.float64).ravel()
            y_arr = np.arange(x_arr.size, dtype=np.float64)
        else:
            y_arr = np.asarray(y, dtype=np.float64).ravel()
            x_arr = np.asarray(x, dtype=np.float64).ravel()
        if x_arr.size != y_arr.size:
            raise ValueError(
                f"stemx() y length ({y_arr.size}) != x length ({x_arr.size})"
            )
        if y_arr.size == 0:
            return self
        base_val = float(baseline) if baseline is not None else float(bottom)
        lc = (
            line_color
            if line_color is not None
            else (linecolor if linecolor is not None else color)
        )
        mc = marker_color if marker_color is not None else color
        lw_val = float(
            linewidth
            if linewidth is not None
            else (lw if lw is not None else rc["linewidth"])
        )
        ms_val = float(
            markersize if markersize is not None else (ms if ms is not None else 5.0)
        )
        self.hlines(y_arr, base_val, x_arr, color=lc, lw=lw_val, alpha=float(alpha))
        self.scatter(
            x_arr,
            y_arr,
            s=ms_val**2,
            color=mc,
            marker=marker,
            alpha=float(alpha),
            label=label,
        )
        return self

    def pie(
        self,
        x: Any,
        *,
        explode: Any = None,
        labels: Sequence[str] | None = None,
        colors: Sequence[str] | None = None,
        cycle: Any = None,
        cycle_kw: dict[str, Any] | None = None,
        edgecolor: str | None = None,
        ec: str | None = None,
        edgefix: Any = None,
        autopct: str | bool | None = None,
        startangle: float = 0.0,
        start_angle_deg: float | None = None,
        show_pct: bool | None = None,
        alpha: float = 1.0,
        zorder: int | None = None,
    ) -> Axes:
        """Draw a pie chart from wedge `values` (auto-extracting `labels` from `pandas.Series.index`)."""
        eff_labels = labels
        if (
            eff_labels is None
            and hasattr(x, "index")
            and not isinstance(x, (list, tuple, np.ndarray))
        ):
            try:
                eff_labels = [str(v) for v in x.index]
            except Exception:
                eff_labels = None
        vals = np.asarray(x, dtype=np.float64)
        eff_colors = list(colors) if colors is not None else None
        if eff_colors is None and (cycle is not None or cycle_kw is not None):
            ckw = dict(cycle_kw) if cycle_kw else {}
            if "N" not in ckw and "samples" not in ckw:
                ckw["N"] = max(1, int(vals.size))
            eff_colors = Cycle(
                cycle if cycle is not None else rc["cycle"], **ckw
            ).colors
        ang = (
            float(start_angle_deg) if start_angle_deg is not None else float(startangle)
        )
        pct = bool(show_pct) if show_pct is not None else bool(autopct)
        _ = (edgecolor, ec, edgefix)
        self._handle.add_pie(
            self._id,
            vals,
            labels=list(eff_labels) if eff_labels is not None else None,
            colors=eff_colors,
            explode=np.asarray(explode, dtype=np.float64)
            if explode is not None
            else None,
            start_angle_deg=ang,
            show_pct=pct,
            alpha=float(alpha),
            zorder=zorder,
        )
        self._last_pie_data = {
            "values": vals.tolist(),
            "labels": list(eff_labels) if eff_labels is not None else None,
            "explode": np.asarray(explode, dtype=np.float64).tolist()
            if explode is not None
            else None,
            "start_angle_deg": ang,
        }
        return self

    def pie_label(
        self,
        labels: Sequence[str] | str | Callable[[float], str] | None = None,
        *,
        values: Any = None,
        fmt: str | Callable[[float], str] | None = None,
        autopct: str | Callable[[float], str] | None = None,
        distance: float = 0.62,
        labeldistance: float | None = None,
        startangle: float | None = None,
        explode: Any = None,
        color: str | None = None,
        fontsize: float | None = None,
        font_size: float | None = None,
        **text_kw: Any,
    ) -> Axes:
        """Annotate pie wedges at their mid-angles using `values`, `labels`, or `fmt`/`autopct`."""
        pie_meta = self._last_pie_data
        if pie_meta is None:
            try:
                doc = json.loads(self._handle.to_json())
                for ax_spec in doc.get("axes", ()):
                    if int(ax_spec.get("id", -1)) == self._id:
                        for ser in reversed(ax_spec.get("series") or []):
                            if isinstance(ser, dict) and "Pie" in ser:
                                p = ser["Pie"]
                                pie_meta = {
                                    "values": p.get("values", []),
                                    "labels": p.get("labels") or None,
                                    "explode": p.get("explode") or None,
                                    "start_angle_deg": float(
                                        p.get("start_angle_deg", 0.0)
                                    ),
                                }
                                break
                        break
            except Exception:
                pie_meta = None

        vals = (
            np.asarray(values, dtype=np.float64).ravel()
            if values is not None
            else (
                np.asarray(pie_meta["values"], dtype=np.float64).ravel()
                if pie_meta is not None
                else np.array([], dtype=np.float64)
            )
        )
        if vals.size == 0:
            raise ValueError(
                "pie_label() requires pie wedge values (call ax.pie(...) first or pass values=)"
            )

        pos_mask = np.isfinite(vals) & (vals > 0.0)
        total = float(np.sum(vals[pos_mask]))
        if total <= 0.0:
            return self

        eff_fmt = fmt if fmt is not None else autopct
        if isinstance(labels, str) or callable(labels):
            eff_fmt = labels
            lbl_seq: Sequence[str] | None = None
        else:
            lbl_seq = labels

        if (
            lbl_seq is None
            and eff_fmt is None
            and pie_meta is not None
            and pie_meta.get("labels")
        ):
            lbl_seq = pie_meta["labels"]

        eff_start = (
            float(startangle)
            if startangle is not None
            else (float(pie_meta["start_angle_deg"]) if pie_meta is not None else 0.0)
        )
        eff_exp = (
            np.asarray(explode, dtype=np.float64).ravel()
            if explode is not None
            else (
                np.asarray(pie_meta["explode"], dtype=np.float64).ravel()
                if (pie_meta is not None and pie_meta.get("explode"))
                else np.zeros(vals.size, dtype=np.float64)
            )
        )
        eff_dist = (
            float(labeldistance) if labeldistance is not None else float(distance)
        )
        has_pie_labels = bool(pie_meta is not None and pie_meta.get("labels"))
        base_r_frac = 0.34 if has_pie_labels else 0.42
        eff_fs = font_size if font_size is not None else fontsize

        cur_deg = eff_start
        for idx, val in enumerate(vals):
            if not np.isfinite(val) or val <= 0.0:
                continue
            frac = float(val) / total
            sweep_deg = frac * 360.0
            amid = math.radians(cur_deg + 0.5 * sweep_deg)
            cur_deg += sweep_deg

            exp_d = (
                float(eff_exp[idx])
                if idx < eff_exp.size
                and np.isfinite(eff_exp[idx])
                and eff_exp[idx] > 0.0
                else 0.0
            )
            r_tot = (exp_d + eff_dist) * base_r_frac
            tx = 0.5 + r_tot * math.cos(amid)
            ty = 0.5 + r_tot * math.sin(amid)

            if lbl_seq is not None and idx < len(lbl_seq):
                text_str = str(lbl_seq[idx])
            elif eff_fmt is not None:
                pct = frac * 100.0
                if callable(eff_fmt):
                    text_str = str(eff_fmt(pct))
                elif "{" in eff_fmt:
                    text_str = eff_fmt.format(pct)
                elif "%" in eff_fmt:
                    text_str = eff_fmt % pct
                else:
                    text_str = format(pct, eff_fmt)
            else:
                text_str = f"{frac * 100.0:.1f}%"

            self.text(
                tx,
                ty,
                text_str,
                color=color,
                fontsize=eff_fs,
                ha="center",
                in_axes_fraction=True,
                **text_kw,
            )
        return self

    def streamplot(
        self,
        *args: Any,
        x: Any = None,
        y: Any = None,
        u: Any = None,
        v: Any = None,
        density: float = 1.0,
        linewidth: float | None = None,
        lw: float | None = None,
        color: str | None = None,
        c: str | None = None,
        cmap: Any = None,
        colormap: Any = None,
        cmap_kw: dict[str, Any] | None = None,
        vmin: float | None = None,
        vmax: float | None = None,
        vcenter: float | None = None,
        norm: Any = None,
        norm_kw: dict[str, Any] | None = None,
        levels: Any = None,
        values: Any = None,
        discrete: bool | None = None,
        robust: bool | float | tuple[float, float] | None = None,
        symmetric: bool = False,
        positive: bool = False,
        negative: bool = False,
        nozero: bool = False,
        extend: str | None = None,
        arrowsize: float | None = None,
        arrow_size: float = 4.0,
        alpha: float = 1.0,
        label: str | None = None,
        zorder: int | None = None,
        colorbar: Any = None,
        colorbar_kw: dict[str, Any] | None = None,
        legend: Any = None,
        legend_kw: dict[str, Any] | None = None,
    ) -> Mappable | Axes:
        """Draw continuous streamlines of a 2D vector field ``(u, v)``.

        Parameters
        ----------
        *args : array-like
            ``(u, v)`` or ``(x, y, u, v)`` regular grid coordinates and velocity components.
        density : float, default 1.0
            Streamline seeding density multiplier.
        color, cmap, linewidth, arrow_size : Any, optional
            Uniform color or speed-mapped colormap, stroke width, and arrowhead size.

        Returns
        -------
        Mappable or Axes
            ``Mappable`` when colored by ``cmap``, otherwise this ``Axes``.

        Example
        -------
        >>> fig, ax = plt.subplots()
        >>> ax.streamplot(x, y, u, v, density=1.2, cmap="viridis")
        """
        if len(args) == 2:
            u, v = args[0], args[1]
        elif len(args) == 4:
            x, y, u, v = args[0], args[1], args[2], args[3]
        elif len(args) != 0 or u is None or v is None:
            raise TypeError("streamplot() expects (U, V) or (X, Y, U, V)")

        u_arr = np.asarray(u, dtype=np.float64)
        v_arr = np.asarray(v, dtype=np.float64)
        if x is None:
            x_arr = np.arange(u_arr.shape[1], dtype=np.float64)
        else:
            x_arr = np.asarray(x, dtype=np.float64)
        if y is None:
            y_arr = np.arange(u_arr.shape[0], dtype=np.float64)
        else:
            y_arr = np.asarray(y, dtype=np.float64)
        raw_cmap = cmap if cmap is not None else colormap
        raw_color = color if color is not None else c
        resolved_color: str | None = None
        color_field: np.ndarray | None = None
        if raw_color is not None:
            if isinstance(raw_color, str):
                resolved_color = raw_color
            elif (
                isinstance(raw_color, (tuple, list))
                and len(raw_color) in (3, 4)
                and all(isinstance(v, (int, float, np.number)) for v in raw_color)
            ):
                resolved_color = rgba_to_hex(
                    tuple(float(v) for v in raw_color),
                    include_alpha=(len(raw_color) == 4),
                )
            else:
                color_field = np.asarray(raw_color, dtype=np.float64)
        resolved_lw = linewidth if linewidth is not None else lw
        resolved_arrow = (
            float(arrowsize) if arrowsize is not None else float(arrow_size)
        )

        mappable: Mappable | None = None
        if raw_cmap is not None or cmap_kw or color_field is not None:
            field_vals = (
                color_field if color_field is not None else np.hypot(u_arr, v_arr)
            )
            mappable = self._resolve_2d_style(
                field_vals,
                cmap=raw_cmap,
                cmap_kw=cmap_kw,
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
            resolved_cmap: str | None = mappable.colormap
        else:
            resolved_cmap = None

        self._handle.add_streamplot(
            self._id,
            x_arr,
            y_arr,
            u_arr,
            v_arr,
            density=float(density),
            color=resolved_color,
            colormap=resolved_cmap,
            linewidth=resolved_lw,
            arrow_size=resolved_arrow,
            alpha=float(alpha),
            label=label,
            zorder=zorder,
        )
        self._maybe_add_guides(
            mappable,
            colorbar=colorbar,
            colorbar_kw=colorbar_kw,
            legend=legend,
            legend_kw=legend_kw,
        )
        if mappable is not None:
            return mappable
        return self

    stream = streamplot

    def stackplot(
        self,
        x: Any,
        *args: Any,
        labels: Sequence[str] | None = None,
        colors: Sequence[str] | None = None,
        baseline: str = "zero",
        alpha: float = 0.85,
        edgecolor: str | None = None,
        edgewidth: float | None = None,
        zorder: int | None = None,
    ) -> Axes:
        """Draw a stacked area plot via cumulative `fill_between` layers."""
        if len(args) == 0:
            raise ValueError("stackplot() requires at least one y array")
        if len(args) == 1:
            arr = np.asarray(args[0], dtype=np.float64)
            if arr.ndim == 2:
                ys = [arr[i] for i in range(arr.shape[0])]
            else:
                ys = [np.ravel(arr)]
        else:
            ys = [np.asarray(a, dtype=np.float64).ravel() for a in args]

        x_num, x_cats, x_dt = to_numeric_or_categorical(x)
        self._apply_auto_axis_types(x_cats, None, x_dt, False)

        y_stack = np.vstack(ys)
        n_layers, n_pts = y_stack.shape
        if x_num.size != n_pts:
            raise ValueError(
                f"stackplot() x length ({x_num.size}) != y length ({n_pts})"
            )

        base_mode = baseline.strip().lower()
        if base_mode == "zero":
            first_line = np.zeros(n_pts, dtype=np.float64)
        elif base_mode == "sym":
            first_line = -0.5 * np.sum(y_stack, axis=0)
        elif base_mode == "wiggle":
            total = np.sum(y_stack, axis=0)
            m = n_layers
            weighted = np.zeros(n_pts, dtype=np.float64)
            for i in range(m):
                weighted += (m - i) * y_stack[i]
            first_line = -weighted / (m + 1.0)
        else:
            raise ValueError(f"Unknown stackplot baseline: {baseline!r}")

        cum = first_line.copy()
        lbl_list = list(labels) if labels is not None else [None] * n_layers
        col_list = list(colors) if colors is not None else [None] * n_layers

        for i in range(n_layers):
            next_cum = cum + y_stack[i]
            self._handle.add_fill_between(
                self._id,
                x_num,
                cum,
                y2=next_cum,
                color=col_list[i] if i < len(col_list) else None,
                alpha=float(alpha),
                edgecolor=edgecolor,
                edgewidth=edgewidth,
                label=lbl_list[i] if i < len(lbl_list) else None,
                zorder=zorder,
            )
            cum = next_cum
        return self

    def axhline(
        self,
        y: Any = 0.0,
        xmin: float = 0.0,
        xmax: float = 1.0,
        *,
        color: str | None = None,
        c: str | None = None,
        linewidth: float | None = None,
        lw: float | None = None,
        linestyle: str | None = None,
        ls: str | None = None,
        alpha: float = 1.0,
        label: str | None = None,
        zorder: float | None = None,
        clip_on: bool | None = None,
        **extra_kwargs: Any,
    ) -> Axes:
        """Add a horizontal reference line across the axes."""
        if _mp_data.is_datetime_scalar(y):
            self._is_datetime_y = True
        eff_col = color if color is not None else c
        eff_lw = linewidth if linewidth is not None else lw
        eff_ls = linestyle if linestyle is not None else ls
        self._handle.add_hline(
            self._id,
            _mp_data.coerce_coord_scalar(y),
            xmin_frac=float(xmin),
            xmax_frac=float(xmax),
            color=eff_col,
            linewidth=eff_lw,
            linestyle=eff_ls,
            alpha=float(alpha),
            label=label,
            zorder=int(round(zorder)) if zorder is not None else None,
        )
        self.lines.append(
            _ArtistHandle(
                self,
                kind="line",
                label=label,
                color=eff_col,
                linewidth=eff_lw,
                linestyle=eff_ls,
                alpha=float(alpha),
            )
        )
        return self

    def axvline(
        self,
        x: Any = 0.0,
        ymin: float = 0.0,
        ymax: float = 1.0,
        *,
        color: str | None = None,
        c: str | None = None,
        linewidth: float | None = None,
        lw: float | None = None,
        linestyle: str | None = None,
        ls: str | None = None,
        alpha: float = 1.0,
        label: str | None = None,
        zorder: float | None = None,
        clip_on: bool | None = None,
        **extra_kwargs: Any,
    ) -> Axes:
        """Add a vertical reference line across the axes."""
        if _mp_data.is_datetime_scalar(x):
            self._is_datetime_x = True
        eff_col = color if color is not None else c
        eff_lw = linewidth if linewidth is not None else lw
        eff_ls = linestyle if linestyle is not None else ls
        self._handle.add_vline(
            self._id,
            _mp_data.coerce_coord_scalar(x),
            ymin_frac=float(ymin),
            ymax_frac=float(ymax),
            color=eff_col,
            linewidth=eff_lw,
            linestyle=eff_ls,
            alpha=float(alpha),
            label=label,
            zorder=int(round(zorder)) if zorder is not None else None,
        )
        self.lines.append(
            _ArtistHandle(
                self,
                kind="line",
                label=label,
                color=eff_col,
                linewidth=eff_lw,
                linestyle=eff_ls,
                alpha=float(alpha),
            )
        )
        return self

    def axhspan(
        self,
        ymin: Any,
        ymax: Any,
        xmin: float = 0.0,
        xmax: float = 1.0,
        *,
        color: str | None = None,
        facecolor: str | None = None,
        fc: str | None = None,
        alpha: float = 0.25,
        edgecolor: str | None = None,
        ec: str | None = None,
        linewidth: float | None = None,
        lw: float | None = None,
        label: str | None = None,
        hatch: str | None = None,
        zorder: int | None = None,
        clip_on: bool | None = None,
        **extra_kwargs: Any,
    ) -> Axes:
        """Add a horizontal shaded rectangle across the axes."""
        if _mp_data.is_datetime_scalar(ymin) or _mp_data.is_datetime_scalar(ymax):
            self._is_datetime_y = True
        eff_col = (
            color if color is not None else (facecolor if facecolor is not None else fc)
        )
        eff_ec = edgecolor if edgecolor is not None else ec
        eff_lw = linewidth if linewidth is not None else lw
        if eff_lw is not None and float(eff_lw) <= 0.0:
            eff_ec = "none"
        self._handle.add_hspan(
            self._id,
            _mp_data.coerce_coord_scalar(ymin),
            _mp_data.coerce_coord_scalar(ymax),
            xmin_frac=float(xmin),
            xmax_frac=float(xmax),
            color=_coerce_single_color(eff_col),
            alpha=float(alpha),
            edgecolor=_coerce_single_color(eff_ec),
            linewidth=None if eff_lw is None else float(eff_lw),
            label=label,
            hatch=hatch,
            zorder=None if zorder is None else int(round(float(zorder))),
        )
        return self

    def axvspan(
        self,
        xmin: Any,
        xmax: Any,
        ymin: float = 0.0,
        ymax: float = 1.0,
        *,
        color: str | None = None,
        facecolor: str | None = None,
        fc: str | None = None,
        alpha: float = 0.25,
        edgecolor: str | None = None,
        ec: str | None = None,
        linewidth: float | None = None,
        lw: float | None = None,
        label: str | None = None,
        hatch: str | None = None,
        zorder: int | None = None,
        clip_on: bool | None = None,
        **extra_kwargs: Any,
    ) -> Axes:
        """Add a vertical shaded rectangle across the axes."""
        if _mp_data.is_datetime_scalar(xmin) or _mp_data.is_datetime_scalar(xmax):
            self._is_datetime_x = True
        eff_col = (
            color if color is not None else (facecolor if facecolor is not None else fc)
        )
        eff_ec = edgecolor if edgecolor is not None else ec
        eff_lw = linewidth if linewidth is not None else lw
        if eff_lw is not None and float(eff_lw) <= 0.0:
            eff_ec = "none"
        self._handle.add_vspan(
            self._id,
            _mp_data.coerce_coord_scalar(xmin),
            _mp_data.coerce_coord_scalar(xmax),
            ymin_frac=float(ymin),
            ymax_frac=float(ymax),
            color=_coerce_single_color(eff_col),
            alpha=float(alpha),
            edgecolor=_coerce_single_color(eff_ec),
            linewidth=None if eff_lw is None else float(eff_lw),
            label=label,
            hatch=hatch,
            zorder=None if zorder is None else int(round(float(zorder))),
        )
        return self

    def add_rect(
        self,
        x_or_xy: float | tuple[float, float],
        y_or_width: float,
        width_or_height: float,
        height: float | None = None,
        *,
        facecolor: str | None = None,
        color: str | None = None,
        edgecolor: str | None = None,
        edgewidth: float | None = None,
        linewidth: float | None = None,
        alpha: float = 1.0,
        hatch: str | None = None,
        zorder: int | float | None = None,
    ) -> Axes:
        """Add a rectangle patch (`add_rect((x, y), width, height)` or `add_rect(x, y, width, height)`)."""
        if isinstance(x_or_xy, (tuple, list, np.ndarray)):
            rx, ry = float(x_or_xy[0]), float(x_or_xy[1])
            rw, rh = float(y_or_width), float(width_or_height)
        else:
            if height is None:
                raise TypeError(
                    "add_rect(x, y, width, height) requires 4 positional arguments"
                )
            rx, ry = float(x_or_xy), float(y_or_width)
            rw, rh = float(width_or_height), float(height)
        self._handle.add_rect(
            self._id,
            rx,
            ry,
            rw,
            rh,
            facecolor=facecolor if facecolor is not None else color,
            edgecolor=edgecolor,
            edgewidth=edgewidth if edgewidth is not None else linewidth,
            alpha=float(alpha),
            hatch=hatch,
            zorder=round(float(zorder)) if zorder is not None else None,
        )
        return self

    def add_circle(
        self,
        cx_or_xy: float | tuple[float, float],
        cy_or_radius: float,
        radius: float | None = None,
        *,
        facecolor: str | None = None,
        color: str | None = None,
        edgecolor: str | None = None,
        edgewidth: float | None = None,
        linewidth: float | None = None,
        alpha: float = 1.0,
        hatch: str | None = None,
        zorder: int | float | None = None,
    ) -> Axes:
        """Add a circle patch (`add_circle((cx, cy), radius)` or `add_circle(cx, cy, radius)`)."""
        if isinstance(cx_or_xy, (tuple, list, np.ndarray)):
            cx, cy = float(cx_or_xy[0]), float(cx_or_xy[1])
            rad = float(cy_or_radius)
        else:
            if radius is None:
                raise TypeError(
                    "add_circle(cx, cy, radius) requires 3 positional arguments"
                )
            cx, cy = float(cx_or_xy), float(cy_or_radius)
            rad = float(radius)
        self._handle.add_circle(
            self._id,
            cx,
            cy,
            rad,
            facecolor=facecolor if facecolor is not None else color,
            edgecolor=edgecolor,
            edgewidth=edgewidth if edgewidth is not None else linewidth,
            alpha=float(alpha),
            hatch=hatch,
            zorder=round(float(zorder)) if zorder is not None else None,
        )
        return self

    def add_polygon(
        self,
        points: Any,
        *,
        facecolor: str | None = None,
        color: str | None = None,
        edgecolor: str | None = None,
        edgewidth: float | None = None,
        linewidth: float | None = None,
        alpha: float = 1.0,
        hatch: str | None = None,
        zorder: int | float | None = None,
    ) -> Axes:
        """Add a closed polygon patch from `(N, 2)` coordinates."""
        pts = np.asarray(points, dtype=np.float64)
        self._handle.add_polygon(
            self._id,
            pts,
            facecolor=facecolor if facecolor is not None else color,
            edgecolor=edgecolor,
            edgewidth=edgewidth if edgewidth is not None else linewidth,
            alpha=float(alpha),
            hatch=hatch,
            zorder=round(float(zorder)) if zorder is not None else None,
        )
        return self

    def text(
        self,
        *args: Any,
        x: Any = None,
        y: Any = None,
        s: str | None = None,
        color: str | None = None,
        fontsize: float | str | None = None,
        font_size: float | str | None = None,
        size: float | str | None = None,
        ha: str | None = None,
        horizontalalignment: str | None = None,
        va: str | None = None,
        verticalalignment: str | None = None,
        weight: str | None = None,
        fontweight: str | None = None,
        fontstyle: str | None = None,
        style: str | None = None,
        linespacing: float | None = None,
        align: str | None = None,
        transform: Any = None,
        in_axes_fraction: bool | None = None,
        rotation: float | str | None = None,
        rotation_deg: float | None = None,
        border: bool | None = None,
        bordercolor: str | None = None,
        borderwidth: float | None = None,
        bbox: bool | dict[str, Any] | None = None,
        bboxcolor: str | None = None,
        bboxalpha: float | None = None,
        bboxpad: float | None = None,
        **extra_kwargs: Any,
    ) -> Axes:
        """Add styled text at ``(x, y)`` in data, axes-fraction, or WCS world coordinates.

        Parameters
        ----------
        *args : float or str
            ``(x, y, s)`` (or barycentric ``(t, l, r, s)`` on ternary axes).
        color, fontsize, weight : Any, optional
            Text color, size in points, and font weight.
        ha, va : str, optional
            Horizontal (``"left"``, ``"center"``, ``"right"``) and vertical alignment.
        transform : {"data", "axes", "figure"} or Transform, optional
            Coordinate system for ``(x, y)`` (default ``"data"``).
        bbox, border : bool or dict, optional
            Optional background callout box or text halo outline.

        Returns
        -------
        Axes
            This axes for chaining.

        Example
        -------
        >>> fig, ax = plt.subplots(); ax.plot([0, 1], [0, 1])
        >>> ax.text(0.5, 0.85, "Peak", transform="axes", ha="center")
        """
        if args:
            if (
                self._is_ternary
                and len(args) >= 4
                and transform != "axes"
                and not in_axes_fraction
            ):
                tx_arr, ty_arr = self._project_ternary(args[0], args[1], args[2])
                x, y, s = (
                    float(np.asarray(tx_arr).ravel()[0]),
                    float(np.asarray(ty_arr).ravel()[0]),
                    str(args[3]),
                )
            else:
                if len(args) >= 1 and x is None:
                    x = args[0]
                if len(args) >= 2 and y is None:
                    y = args[1]
                if len(args) >= 3 and s is None:
                    s = args[2]
        if x is None or y is None or s is None:
            raise TypeError("text() requires (x, y, s) or (t, l, r, s) on ternary axes")
        if _is_wcs_transform(transform):
            px_arr, py_arr = transform_xy_for_wcs(self, x, y, transform)
            tx, ty = float(px_arr[0]), float(py_arr[0])
            frac = False
        else:
            frac = (
                bool(in_axes_fraction)
                if in_axes_fraction is not None
                else (transform == "axes")
            )
            if frac:
                tx, ty = float(x), float(y)
            else:
                tx = _mp_data.coerce_coord_scalar(x)
                ty = _mp_data.coerce_coord_scalar(y)
        eff_fs_raw = (
            font_size
            if font_size is not None
            else (fontsize if fontsize is not None else size)
        )
        eff_fs = _coerce_fontsize_pt(eff_fs_raw)
        eff_align = (
            align
            if align is not None
            else (ha if ha is not None else horizontalalignment)
        )
        eff_valign = va if va is not None else verticalalignment
        eff_weight = fontweight if fontweight is not None else weight
        style_kw = _resolve_text_style(
            rotation=rotation,
            rotation_deg=rotation_deg,
            fontstyle=fontstyle,
            style=style,
            border=border,
            bordercolor=bordercolor,
            borderwidth=borderwidth,
            bbox=bbox,
            bboxcolor=bboxcolor,
            bboxalpha=bboxalpha,
            bboxpad=bboxpad,
            fontsize=eff_fs,
        )
        if isinstance(transform, str) and transform.strip().lower() == "figure":
            fig_style_kw = {
                k: v
                for k, v in style_kw.items()
                if k not in ("bbox_radius_pt", "bbox_linewidth")
            }
            self._handle.add_figure_annotation(
                str(s),
                float(x),
                float(y),
                color=color,
                font_size=eff_fs,
                align=eff_align,
                valign=eff_valign,
                font_weight=str(eff_weight) if eff_weight is not None else None,
                linespacing=float(linespacing) if linespacing is not None else None,
                **fig_style_kw,
            )
        else:
            self._handle.add_annotation(
                self._id,
                str(s),
                tx,
                ty,
                color=color,
                font_size=eff_fs,
                align=eff_align,
                valign=eff_valign,
                font_weight=str(eff_weight) if eff_weight is not None else None,
                linespacing=float(linespacing) if linespacing is not None else None,
                in_axes_fraction=frac,
                **style_kw,
            )
        txt_proxy = _TextProxy(
            str(s),
            position=(tx, ty),
            fontfamily=extra_kwargs.get("fontfamily", extra_kwargs.get("family")),
            fontname=extra_kwargs.get("fontname", extra_kwargs.get("name")),
        )
        self.texts.append(txt_proxy)
        return self

    def card(
        self,
        x: float,
        y: float,
        width: float,
        height: float,
        *,
        title: str | None = None,
        body: str | None = None,
        subtitle: str | None = None,
        footer: str | None = None,
        radius: float = 0.06,
        facecolor: str | None = None,
        edgecolor: str | None = None,
        accent: str | None = None,
        accent_side: str | None = "left",
        title_color: str | None = None,
        body_color: str | None = None,
        subtitle_color: str | None = None,
        title_size: float = 10.0,
        body_size: float = 8.6,
        subtitle_size: float = 7.6,
        pad: float = 0.09,
        divider: bool = True,
        shadow: bool = False,
        alpha: float = 0.96,
        linewidth: float = 0.95,
        coords: str = "data",
        wrap_chars: int | None = None,
        zorder: int = 20,
    ) -> Any:
        """Draw a rounded-rectangle callout card with title, optional divider, and wrapped body text."""
        from .card import draw_card as _draw_card

        return _draw_card(
            self,
            x,
            y,
            width,
            height,
            title=title,
            body=body,
            subtitle=subtitle,
            footer=footer,
            radius=radius,
            facecolor=facecolor,
            edgecolor=edgecolor,
            accent=accent,
            accent_side=accent_side,
            title_color=title_color,
            body_color=body_color,
            subtitle_color=subtitle_color,
            title_size=title_size,
            body_size=body_size,
            subtitle_size=subtitle_size,
            pad=pad,
            divider=divider,
            shadow=shadow,
            alpha=alpha,
            linewidth=linewidth,
            coords=coords,
            wrap_chars=wrap_chars,
            zorder=zorder,
        )

    def annotate(
        self,
        text: str,
        xy: Any,
        xytext: Any = None,
        arrowprops: dict[str, Any] | None = None,
        *,
        xycoords: Any = "data",
        textcoords: Any = None,
        color: str | None = None,
        fontsize: float | str | None = None,
        font_size: float | str | None = None,
        size: float | str | None = None,
        ha: str | None = None,
        horizontalalignment: str | None = None,
        va: str | None = None,
        verticalalignment: str | None = None,
        weight: str | None = None,
        fontweight: str | None = None,
        fontstyle: str | None = None,
        style: str | None = None,
        linespacing: float | None = None,
        align: str | None = None,
        transform: Any = None,
        in_axes_fraction: bool = False,
        linewidth: float | None = None,
        lw: float | None = None,
        head_length: float = 6.0,
        head_width: float = 4.0,
        rotation: float | str | None = None,
        rotation_deg: float | None = None,
        border: bool | None = None,
        bordercolor: str | None = None,
        borderwidth: float | None = None,
        bbox: bool | dict[str, Any] | None = None,
        bboxcolor: str | None = None,
        bboxalpha: float | None = None,
        bboxpad: float | None = None,
        **extra_kwargs: Any,
    ) -> Axes:
        """Annotate a data or axes point ``xy`` with text and an optional styled arrow.

        Parameters
        ----------
        text : str
            Annotation label string.
        xy : tuple[float, float]
            Target point coordinates in ``xycoords``.
        xytext : tuple[float, float], optional
            Text anchor coordinates (defaults to ``xy``).
        arrowprops : dict, optional
            Arrow styling (``color``, ``lw``, ``arrowstyle``, ``connectionstyle``).
        xycoords, textcoords : str or Transform, optional
            Coordinate systems (``"data"``, ``"axes fraction"``, ``"offset points"``).

        Returns
        -------
        Axes
            This axes for chaining.

        Example
        -------
        >>> fig, ax = plt.subplots(); ax.plot([0, 1, 2], [0, 2, 1])
        >>> ax.annotate("Max", xy=(1, 2), xytext=(1.3, 1.8), arrowprops={"color": "#222"})
        """
        from .annotate_helpers import (
            draw_styled_arrow as _draw_styled_arrow,
            resolve_coord as _resolve_coord,
        )

        fs_raw = (
            font_size
            if font_size is not None
            else (fontsize if fontsize is not None else size)
        )
        fs = _coerce_fontsize_pt(fs_raw)
        eff_ha = (
            align
            if align is not None
            else (ha if ha is not None else horizontalalignment)
        )
        eff_va = va if va is not None else verticalalignment
        eff_weight_raw = fontweight if fontweight is not None else weight
        eff_weight = str(eff_weight_raw) if eff_weight_raw is not None else None
        eff_in_axes_frac = bool(in_axes_fraction)
        if _is_wcs_transform(transform):
            if _is_skycoord(xy):
                px_arr, py_arr = transform_xy_for_wcs(self, xy, None, transform)
            else:
                px_arr, py_arr = transform_xy_for_wcs(self, xy[0], xy[1], transform)
            xy_resolved = (float(px_arr[0]), float(py_arr[0]))
            if xytext is not None:
                if _is_skycoord(xytext):
                    tx_arr, ty_arr = transform_xy_for_wcs(self, xytext, None, transform)
                else:
                    tx_arr, ty_arr = transform_xy_for_wcs(
                        self, xytext[0], xytext[1], transform
                    )
                xytext_resolved: tuple[float, float] | None = (
                    float(tx_arr[0]),
                    float(ty_arr[0]),
                )
            else:
                xytext_resolved = None
        else:
            if xycoords == "data" and not eff_in_axes_frac:
                xy_resolved = (
                    _mp_data.coerce_coord_scalar(xy[0]),
                    _mp_data.coerce_coord_scalar(xy[1]),
                )
            elif xycoords == "data" and eff_in_axes_frac:
                xy_resolved = (float(xy[0]), float(xy[1]))
            else:
                xy_resolved = _resolve_coord(self, xy, xycoords)
                eff_in_axes_frac = False
            if xytext is not None:
                eff_textcoords = textcoords if textcoords is not None else xycoords
                if eff_textcoords == "data" and not eff_in_axes_frac:
                    xytext_resolved = (
                        _mp_data.coerce_coord_scalar(xytext[0]),
                        _mp_data.coerce_coord_scalar(xytext[1]),
                    )
                elif eff_textcoords == "data" and eff_in_axes_frac:
                    xytext_resolved = (float(xytext[0]), float(xytext[1]))
                else:
                    xytext_resolved = _resolve_coord(
                        self, xytext, eff_textcoords, ref_xy=xy_resolved
                    )
                    eff_in_axes_frac = False
            else:
                xytext_resolved = None

        style_kw = _resolve_text_style(
            rotation=rotation,
            rotation_deg=rotation_deg,
            fontstyle=fontstyle,
            style=style,
            border=border,
            bordercolor=bordercolor,
            borderwidth=borderwidth,
            bbox=bbox,
            bboxcolor=bboxcolor,
            bboxalpha=bboxalpha,
            bboxpad=bboxpad,
            fontsize=fs,
        )

        if arrowprops is not None:
            props = dict(arrowprops)
            tx, ty = xytext_resolved if xytext_resolved is not None else xy_resolved
            arrow_lw = (
                linewidth
                if linewidth is not None
                else (lw if lw is not None else props.get("lw", props.get("linewidth")))
            )
            props.setdefault("head_length", props.get("headlength", head_length))
            props.setdefault("head_width", props.get("headwidth", head_width))
            _draw_styled_arrow(
                self,
                xy_resolved,
                (tx, ty),
                props,
                text=str(text) if text else None,
                color=color,
                fontsize=float(fs) if fs is not None else None,
                linewidth=float(arrow_lw) if arrow_lw is not None else None,
                ha=eff_ha,
                va=eff_va,
                font_weight=eff_weight,
                linespacing=float(linespacing) if linespacing is not None else None,
                bbox_kw=style_kw if style_kw else None,
            )
            return self

        tx, ty = xytext_resolved if xytext_resolved is not None else xy_resolved
        self._handle.add_annotation(
            self._id,
            str(text),
            tx,
            ty,
            color=color,
            font_size=fs,
            align=eff_ha,
            valign=eff_va,
            font_weight=eff_weight,
            linespacing=float(linespacing) if linespacing is not None else None,
            in_axes_fraction=eff_in_axes_frac,
            **style_kw,
        )
        return self

    # ------------------------------------------------------------------
    # Twin Axes, Secondary Axes, Marginal Panels & Insets
    # ------------------------------------------------------------------

    def twinx(self, **kwargs: Any) -> Axes:
        """Create a twin axes sharing the X-axis with an independent right-hand Y-axis.

        Parameters
        ----------
        **kwargs : Any
            Optional UltraPlot ``alty(...)`` formatting kwargs (``ylabel``, ``ylim``,
            ``color``, ``yscale``, ``ylocator``, ``yformatter``, ``labelcolor``).

        Returns
        -------
        Axes
            Newly created twin ``Axes`` sharing this axes' X limits.

        Example
        -------
        >>> fig, ax = plt.subplots(); ax.plot(x, temp, color="tab:red")
        >>> ax2 = ax.twinx(ylabel="Pressure (hPa)"); ax2.plot(x, pres)
        """
        try:
            twin_id = self._handle.create_twin_x(self._id, allow_multiple=True)
        except TypeError:
            twin_id = self._handle.create_twin_x(self._id)
        twin = Axes(self._figure, self._handle, twin_id)
        twin._is_twin_x = True
        if kwargs:
            fmt_kw = _prefix_alt_kwargs(kwargs, "y")
            if fmt_kw:
                twin.format(**fmt_kw)
        return twin

    def adjust_text(
        self,
        x: Any,
        y: Any,
        labels: Sequence[str],
        *,
        obstacles: Any = None,
        pad_pt: float = 2.5,
        point_pad_pt: float = 4.0,
        max_iter: int = 150,
        repel_force: float = 1.0,
        pull_force: float = 0.08,
        draw_arrows: bool = True,
        arrow_color: str | None = None,
        arrow_lw: float = 0.7,
        min_arrow_len_pt: float = 6.0,
        fontsize: float | str | None = None,
        color: str | None = None,
        bold: bool = False,
        clamp_to_box: bool = True,
        **kwargs: Any,
    ) -> list[dict[str, Any]]:
        """Place non-overlapping point labels with deterministic collision avoidance.

        Uses Plotato's pure-Rust iterative AABB separation and force-directed
        solver (``adjust_text`` / ``ggrepel``-style) in plot-box point coordinates,
        respecting axis scales (linear, log, symlog, etc.), clamping labels inside
        the axes frame, and drawing optional leader/callout arrows for displaced
        labels.

        Parameters
        ----------
        x, y : array-like of float
            Anchor coordinates in data space.
        labels : sequence of str
            Label text for each ``(x, y)`` anchor point.
        obstacles : array-like, optional
            Optional obstacle points as ``(N, 2)`` pairs or a ``(ox, oy)`` tuple.
            When ``None``, obstacle points are automatically collected from the
            scatter and line series already drawn on this axes.
        pad_pt : float, default 2.5
            Extra whitespace margin around each label bounding box in points.
        point_pad_pt : float, default 4.0
            Exclusion radius around anchor and obstacle points in points.
        max_iter : int, default 150
            Maximum number of solver iterations.
        repel_force : float, default 1.0
            Repulsion step multiplier.
        pull_force : float, default 0.08
            Gentle spring pull toward each label's anchor point.
        draw_arrows : bool, default True
            Draw leader/callout arrows from the label box edge to the anchor when
            displaced by at least ``min_arrow_len_pt``.
        arrow_color : str, optional
            Leader arrow color (defaults to a subtle slate neutral).
        arrow_lw : float, default 0.7
            Leader arrow shaft linewidth in points.
        min_arrow_len_pt : float, default 6.0
            Minimum label displacement in points before a leader arrow is emitted.
        fontsize : float or str, optional
            Label font size in points (defaults to the active theme font size).
        color : str, optional
            Label text color.
        bold : bool, default False
            Render labels in bold weight.
        clamp_to_box : bool, default True
            Clamp every label's full bounding box strictly inside the plot frame.

        Returns
        -------
        list[dict[str, Any]]
            Placed label metadata dicts with keys ``anchor_x``, ``anchor_y``,
            ``label_x``, ``label_y``, ``text``, ``displaced_pt``, ``needs_arrow``.

        Example
        -------
        >>> fig, ax = plt.subplots()
        >>> ax.scatter(x, y)
        >>> ax.adjust_text(x, y, [f"G{i}" for i in range(len(x))])
        """
        extra = dict(kwargs)
        if fontsize is None and "font_size" in extra:
            fontsize = extra.pop("font_size")
        if fontsize is None and "size" in extra:
            fontsize = extra.pop("size")
        if color is None and "text_color" in extra:
            color = extra.pop("text_color")
        if color is None and "c" in extra:
            color = extra.pop("c")
        if "arrow_width" in extra:
            arrow_lw = float(extra.pop("arrow_width"))
        if "lw" in extra:
            arrow_lw = float(extra.pop("lw"))
        if "linewidth" in extra:
            arrow_lw = float(extra.pop("linewidth"))
        if "weight" in extra or "fontweight" in extra:
            w_val = str(extra.pop("weight", extra.pop("fontweight", ""))).lower()
            bold = bold or (
                w_val in {"bold", "semibold", "demibold", "heavy", "700", "800", "900"}
            )
        if extra:
            bad = ", ".join(sorted(extra))
            raise TypeError(f"adjust_text() got unexpected keyword argument(s): {bad}")

        xs = np.asarray(x, dtype=np.float64).ravel()
        ys = np.asarray(y, dtype=np.float64).ravel()
        lbl_list = [str(s) for s in labels]
        if xs.size != ys.size or xs.size != len(lbl_list):
            raise ValueError(
                f"adjust_text: x ({xs.size}), y ({ys.size}), and labels ({len(lbl_list)}) "
                "must have identical lengths"
            )

        obs_arr: np.ndarray | None = None
        if obstacles is not None:
            if (
                isinstance(obstacles, tuple)
                and len(obstacles) == 2
                and not np.isscalar(obstacles[0])
                and not np.isscalar(obstacles[1])
            ):
                ox = np.asarray(obstacles[0], dtype=np.float64).ravel()
                oy = np.asarray(obstacles[1], dtype=np.float64).ravel()
                if ox.size != oy.size:
                    raise ValueError(
                        f"adjust_text: obstacles tuple lengths ({ox.size}, {oy.size}) mismatch"
                    )
                obs_arr = np.column_stack([ox, oy]) if ox.size > 0 else None
            else:
                arr = np.asarray(obstacles, dtype=np.float64)
                if arr.size > 0:
                    if arr.ndim != 2 or arr.shape[1] != 2:
                        raise ValueError(
                            f"adjust_text: obstacles must have shape (N, 2) or be (ox, oy), got {arr.shape}"
                        )
                    obs_arr = np.ascontiguousarray(arr)

        fs_pt = _coerce_unit_pt(fontsize) if fontsize is not None else None
        col_str = (
            color
            if isinstance(color, str)
            else (rgba_to_hex(parse_color_rgba(color)) if color is not None else None)
        )
        arr_col_str = (
            arrow_color
            if isinstance(arrow_color, str)
            else (
                rgba_to_hex(parse_color_rgba(arrow_color))
                if arrow_color is not None
                else None
            )
        )

        placed: list[dict[str, Any]] = self._handle.add_adjusted_labels(
            self._id,
            xs,
            ys,
            lbl_list,
            obstacles=obs_arr,
            pad_pt=float(pad_pt),
            point_pad_pt=float(point_pad_pt),
            max_iter=int(max_iter),
            repel_force=float(repel_force),
            pull_force=float(pull_force),
            min_arrow_len_pt=float(min_arrow_len_pt),
            draw_arrows=bool(draw_arrows),
            arrow_color=arr_col_str,
            arrow_width=float(arrow_lw),
            text_color=col_str,
            font_size=fs_pt,
            bold=bool(bold),
            clamp_to_box=bool(clamp_to_box),
        )
        if self._figure is not None:
            self._figure._notify_live_viewer()
        return placed

    def twiny(self, **kwargs: Any) -> Axes:
        """Create a twin axes sharing the Y-axis with an independent top X-axis.

        Parameters
        ----------
        **kwargs : Any
            Optional UltraPlot ``altx(...)`` formatting kwargs (``xlabel``, ``xlim``,
            ``color``, ``xscale``, ``xlocator``, ``xformatter``, ``labelcolor``).

        Returns
        -------
        Axes
            Newly created twin ``Axes`` sharing this axes' Y limits.

        Example
        -------
        >>> fig, ax = plt.subplots(); ax.plot(wl, flux)
        >>> ax2 = ax.twiny(xlabel="Frequency (THz)")
        """
        try:
            twin_id = self._handle.create_twin_y(self._id, allow_multiple=True)
        except TypeError:
            twin_id = self._handle.create_twin_y(self._id)
        twin = Axes(self._figure, self._handle, twin_id)
        twin._is_twin_y = True
        if kwargs:
            fmt_kw = _prefix_alt_kwargs(kwargs, "x")
            if fmt_kw:
                twin.format(**fmt_kw)
        return twin

    alty = twinx
    altx = twiny

    def panel(
        self,
        side: PanelSide | str = "r",
        width: float | str | None = 0.5,
        pad: float | str | None = None,
        *,
        loc: PanelSide | str | None = None,
        share: bool | None = None,
        space: float | str | None = None,
    ) -> Axes:
        """Attach a slim marginal panel axes along one side of this axes.

        Parameters
        ----------
        side : {"r", "l", "t", "b", "right", "left", "top", "bottom"}, default "r"
            Side of the host axes where the panel is docked.
        width : float or str, default 0.5
            Panel thickness in inches or unit string (e.g. ``"1.2cm"``, ``"6em"``).
        pad : float or str, optional
            Gap between the host axes and the panel.
        share : bool, optional
            Share the parallel data axis with the host axes.

        Returns
        -------
        Axes
            Newly attached marginal panel ``Axes``.

        Example
        -------
        >>> fig, ax = plt.subplots(); ax.scatter(x, y)
        >>> pax = ax.panel("t", width=0.6); pax.hist(x, bins=20)
        """
        resolved_side = loc if loc is not None else side
        eff_pad = pad if pad is not None else space
        panel_id = self._handle.create_panel(
            self._id,
            side=resolved_side,
            width_in=_coerce_unit_in(width),
            pad_pt=_coerce_unit_pt(eff_pad),
            share=bool(share) if share is not None else None,
        )
        pax = Axes(self._figure, self._handle, panel_id)
        side_map = {
            "l": "left",
            "left": "left",
            "r": "right",
            "right": "right",
            "t": "top",
            "top": "top",
            "b": "bottom",
            "bottom": "bottom",
        }
        norm_side = side_map.get(str(resolved_side).strip().lower(), "right")
        pax._panel_side = norm_side
        pax._panel_parent = self
        self._panel_dict.setdefault(norm_side, []).append(pax)
        return pax

    panel_axes = panel

    def inset_axes(
        self,
        bounds: Any,
        *,
        transform: Any = None,
        indicate_zoom: bool | None = None,
        zoom: bool | None = None,
        indicator_color: str = "#22252A",
        indicator_linewidth: float | None = None,
        indicator_facecolor: str | None = None,
        indicator_dashed: bool = False,
        zoom_kw: Mapping[str, Any] | None = None,
        **extra_kwargs: Any,
    ) -> Axes:
        """Create a zoomed or floating inset axes inside this axes (alias: ``ax.inset``).

        Parameters
        ----------
        bounds : sequence of 4 floats
            Inset rectangle ``[x, y, width, height]`` in host axes-fraction coordinates
            (or in data/figure coordinates when ``transform=`` is specified).
        transform : {"axes", "data", "figure"}, optional
            Coordinate space for ``bounds``.
        zoom, indicate_zoom : bool, optional
            Draw a zoom-region box and connector lines from the host axes (default ``True``).
        zoom_kw : mapping, optional
            Styling for the zoom indicator box/connectors (``ec``, ``fc``, ``lw``, ``ls``, ``alpha``).

        Returns
        -------
        Axes
            Newly created inset ``Axes``.

        Example
        -------
        >>> fig, ax = plt.subplots(); ax.plot(x, y)
        >>> ix = ax.inset([0.55, 0.55, 0.4, 0.4]); ix.plot(x, y); ix.format(xlim=(2, 3))
        """
        # Support packaged ((x, y, w, h), transform) anchor tuple
        if (
            isinstance(bounds, (tuple, list))
            and len(bounds) == 2
            and isinstance(bounds[0], (tuple, list, np.ndarray))
            and len(bounds[0]) == 4
        ):
            bounds, transform = (
                bounds[0],
                (bounds[1] if transform is None else transform),
            )

        if len(bounds) != 4:
            raise ValueError(
                f"inset_axes bounds must have 4 elements [x, y, w, h], got {len(bounds)}"
            )

        raw_bx, raw_by, raw_bw, raw_bh = (float(b) for b in bounds)
        bx, by, bw, bh = raw_bx, raw_by, raw_bw, raw_bh
        is_data_tx = (
            transform is not None
            and isinstance(transform, str)
            and transform.strip().lower() == "data"
        )
        is_geo_host = self._is_geo_projection()
        if is_data_tx:
            if is_geo_host:
                _, g_lonlim, g_latlim = self._geo_projection_info()
                xlo, xhi = g_lonlim if g_lonlim is not None else (-180.0, 180.0)
                ylo, yhi = g_latlim if g_latlim is not None else (-90.0, 90.0)
                # Ensure host Rust x_bounds/y_bounds match geo lon/lat domain for zoom indicator mapping
                self._handle.format_axes(self._id, xlim=(xlo, xhi), ylim=(ylo, yhi))
            else:
                xlo, xhi = self.get_xlim()
                ylo, yhi = self.get_ylim()
            xspan = xhi - xlo if abs(xhi - xlo) > 1e-12 else 1.0
            yspan = yhi - ylo if abs(yhi - ylo) > 1e-12 else 1.0
            bx = (bx - xlo) / xspan
            by = (by - ylo) / yspan
            bw = bw / abs(xspan)
            bh = bh / abs(yspan)
            bx = max(0.0, min(0.98, bx))
            by = max(0.0, min(0.98, by))
            bw = max(0.005, min(1.0 - bx, bw))
            bh = max(0.005, min(1.0 - by, bh))

        eff_zoom = (
            True
            if (indicate_zoom is None and zoom is None)
            else bool(indicate_zoom if indicate_zoom is not None else zoom)
        )
        zk = dict(zoom_kw) if zoom_kw is not None else {}

        ec_raw = zk.get("ec", zk.get("edgecolor", zk.get("color")))
        eff_ind_color = str(ec_raw) if ec_raw is not None else str(indicator_color)

        lw_raw = zk.get("lw", zk.get("linewidth"))
        eff_ind_lw = (
            float(lw_raw)
            if lw_raw is not None
            else (
                float(indicator_linewidth) if indicator_linewidth is not None else None
            )
        )

        fc_raw = zk.get("fc", zk.get("facecolor"))
        eff_ind_fc = fc_raw if fc_raw is not None else indicator_facecolor
        a_raw = zk.get("a", zk.get("alpha"))
        # Matplotlib/UltraPlot `indicate_inset` defaults to alpha=0.5 when alpha is omitted in zoom_kw
        eff_ind_alpha = float(a_raw) if a_raw is not None else (0.5 if zk else None)
        if eff_ind_alpha is not None and eff_ind_alpha < 1.0 and ec_raw is not None:
            if str(ec_raw).strip().lower() != "none":
                eff_ind_color = set_alpha(eff_ind_color, eff_ind_alpha)
        if eff_ind_fc is not None:
            if str(eff_ind_fc).strip().lower() == "none":
                eff_ind_fc = None
            elif eff_ind_alpha is not None and eff_ind_alpha < 1.0:
                eff_ind_fc = set_alpha(eff_ind_fc, eff_ind_alpha)
            else:
                eff_ind_fc = str(eff_ind_fc)

        ls_raw = zk.get("ls", zk.get("linestyle"))
        if ls_raw is not None:
            eff_ind_dashed = str(ls_raw).strip().lower() in (
                "--",
                ":",
                "-.",
                "dashed",
                "dotted",
            )
        else:
            eff_ind_dashed = bool(indicator_dashed)

        inset_id = self._handle.create_inset(
            self._id,
            [bx, by, bw, bh],
            indicate_zoom=eff_zoom,
            indicator_color=eff_ind_color,
            indicator_linewidth=eff_ind_lw,
            indicator_facecolor=eff_ind_fc,
            indicator_dashed=eff_ind_dashed,
        )
        inset_ax = Axes(self._figure, self._handle, inset_id)
        inset_ax._is_inset = True
        self._insets.append(inset_ax)
        if is_data_tx and not is_geo_host:
            self._data_insets.append((inset_ax, (raw_bx, raw_by, raw_bw, raw_bh)))
        if is_geo_host and extra_kwargs.get("proj") is None:
            # Inherit host's Geo projection on the inset in-place so handle identity is preserved
            try:
                self._handle.inherit_geo_projection(self._id, inset_id)
            except Exception:
                pass
        return inset_ax

    inset = inset_axes

    def _secondary_axis_impl(
        self,
        axis_kind: str,
        location: str,
        functions: tuple[Callable[[Any], Any], Callable[[Any], Any]] | None,
        ticks: Sequence[float] | None,
        labels: Sequence[str] | None,
        label: str | None,
    ) -> Axes:
        loc_norm = location.strip().lower()
        if axis_kind == "x" and loc_norm not in ("top", "t", "bottom", "b"):
            raise ValueError(
                f"secondary_xaxis location must be 'top' or 'bottom', got {location!r}"
            )
        if axis_kind == "y" and loc_norm not in ("right", "r", "left", "l"):
            raise ValueError(
                f"secondary_yaxis location must be 'right' or 'left', got {location!r}"
            )

        if functions is not None:
            if not isinstance(functions, Sequence) or len(functions) != 2:
                raise ValueError(
                    "functions must be a (forward, inverse) 2-tuple of callables"
                )
            fwd, inv = functions
            if not callable(fwd) or not callable(inv):
                raise TypeError("functions=(fwd, inv) elements must both be callable")

            layout = json.loads(self._handle.layout_json())
            ax_layout = _find_axes_layout_entry(layout, self._id)
            if ax_layout is None:
                raise ValueError(f"Axes id {self._id} not found in solved layout")
            bounds_key = "x_bounds" if axis_kind == "x" else "y_bounds"
            h_lo, h_hi = (
                float(ax_layout[bounds_key][0]),
                float(ax_layout[bounds_key][1]),
            )
            if h_lo > h_hi:
                h_lo, h_hi = h_hi, h_lo
            span = max(1e-12, abs(h_hi - h_lo))
            eps = 1e-9 * span

            if ticks is None:
                samples = np.linspace(h_lo, h_hi, 65)
                sec_vals: list[float] = []
                for s in samples:
                    try:
                        v = float(fwd(float(s)))
                        if math.isfinite(v):
                            sec_vals.append(v)
                    except Exception:
                        continue
                if not sec_vals:
                    raise ValueError(
                        "secondary axis forward function produced no finite values"
                    )
                s_lo, s_hi = min(sec_vals), max(sec_vals)
                sec_ticks, step = _compute_nice_ticks(s_lo, s_hi, target_count=6)
            else:
                sec_ticks = [float(v) for v in ticks]
                step = (
                    (max(sec_ticks) - min(sec_ticks)) / max(1, len(sec_ticks) - 1)
                    if len(sec_ticks) > 1
                    else 1.0
                )

            host_ticks: list[float] = []
            tick_labels: list[str] = []
            for idx, s_val in enumerate(sec_ticks):
                try:
                    h_val = float(inv(float(s_val)))
                except Exception:
                    continue
                if not math.isfinite(h_val):
                    continue
                if ticks is None and not (h_lo - eps <= h_val <= h_hi + eps):
                    continue
                host_ticks.append(h_val)
                if labels is not None and idx < len(labels):
                    tick_labels.append(str(labels[idx]))
                else:
                    tick_labels.append(_format_nice_tick(s_val, step))
        else:
            host_ticks = [float(v) for v in ticks] if ticks is not None else []
            if labels is not None:
                tick_labels = [str(lbl) for lbl in labels]
            else:
                tick_labels = [f"{v:g}" for v in host_ticks]

        self._handle.add_secondary_axis(
            self._id,
            side=location,
            tick_values=host_ticks,
            tick_labels=tick_labels,
            label=label,
        )
        return self

    def secondary_xaxis(
        self,
        location: str = "top",
        *,
        functions: tuple[Callable[[Any], Any], Callable[[Any], Any]] | None = None,
        ticks: Sequence[float] | None = None,
        labels: Sequence[str] | None = None,
        label: str | None = None,
    ) -> Axes:
        """Add a secondary X axis on `'top'` or `'bottom'`, optionally mapped via `functions=(fwd, inv)`."""
        return self._secondary_axis_impl("x", location, functions, ticks, labels, label)

    def secondary_yaxis(
        self,
        location: str = "right",
        *,
        functions: tuple[Callable[[Any], Any], Callable[[Any], Any]] | None = None,
        ticks: Sequence[float] | None = None,
        labels: Sequence[str] | None = None,
        label: str | None = None,
    ) -> Axes:
        """Add a secondary Y axis on `'right'` or `'left'`, optionally mapped via `functions=(fwd, inv)`."""
        return self._secondary_axis_impl("y", location, functions, ticks, labels, label)

    def dualx(
        self,
        funcscale: Any = "top",
        *,
        location: str | None = None,
        functions: tuple[Callable[[Any], Any], Callable[[Any], Any]] | None = None,
        ticks: Sequence[float] | None = None,
        labels: Sequence[str] | None = None,
        label: str | None = None,
        **kwargs: Any,
    ) -> Axes:
        """Add a dual X axis (`dualx((fwd, inv))` or `dualx('top', functions=(fwd, inv))`)."""
        if isinstance(funcscale, str):
            loc = funcscale if location is None else location
            funcs = functions
        else:
            loc = "top" if location is None else location
            if functions is not None:
                funcs = functions
            elif isinstance(funcscale, (tuple, list)) and len(funcscale) == 2:
                funcs = (funcscale[0], funcscale[1])
            elif callable(funcscale):
                funcs = (funcscale, funcscale)
            else:
                funcs = None
        ax2 = self._secondary_axis_impl("x", loc, funcs, ticks, labels, label)
        if kwargs:
            ax2.format(**kwargs)
        return ax2

    def dualy(
        self,
        funcscale: Any = "right",
        *,
        location: str | None = None,
        functions: tuple[Callable[[Any], Any], Callable[[Any], Any]] | None = None,
        ticks: Sequence[float] | None = None,
        labels: Sequence[str] | None = None,
        label: str | None = None,
        **kwargs: Any,
    ) -> Axes:
        """Add a dual Y axis (`dualy((fwd, inv))` or `dualy('right', functions=(fwd, inv))`)."""
        if isinstance(funcscale, str):
            loc = funcscale if location is None else location
            funcs = functions
        else:
            loc = "right" if location is None else location
            if functions is not None:
                funcs = functions
            elif isinstance(funcscale, (tuple, list)) and len(funcscale) == 2:
                funcs = (funcscale[0], funcscale[1])
            elif callable(funcscale):
                funcs = (funcscale, funcscale)
            else:
                funcs = None
        ax2 = self._secondary_axis_impl("y", loc, funcs, ticks, labels, label)
        if kwargs:
            ax2.format(**kwargs)
        return ax2

    # ------------------------------------------------------------------
    # UltraPlot Specialized Scientific Plot Types
    # ------------------------------------------------------------------

    @staticmethod
    def _normalize_distribution_groups(
        data: Any,
    ) -> tuple[list[np.ndarray], list[str] | None]:
        """Normalize dict, DataFrame, 2D array, or sequence-of-arrays into `(groups, labels)`."""
        if hasattr(data, "columns") and hasattr(data, "iloc"):
            cols = [str(c) for c in data.columns]
            groups = [
                np.asarray(data[c], dtype=np.float64).ravel() for c in data.columns
            ]
            return groups, cols
        if isinstance(data, Mapping):
            labels = [str(k) for k in data.keys()]
            groups = [np.asarray(v, dtype=np.float64).ravel() for v in data.values()]
            return groups, labels
        if isinstance(data, np.ndarray) and data.ndim == 2:
            return [
                np.asarray(data[:, i], dtype=np.float64).ravel()
                for i in range(data.shape[1])
            ], None
        if is_sequence_of_sequences(data):
            return [np.asarray(g, dtype=np.float64).ravel() for g in data], None
        return [np.asarray(data, dtype=np.float64).ravel()], None

    @staticmethod
    def _normalize_color_list(colors: Any) -> list[str] | None:
        if colors is None:
            return None
        if isinstance(colors, str):
            return [colors]
        if isinstance(colors, Cycle):
            return list(colors.colors)
        if isinstance(colors, Sequence):
            return [str(c) for c in colors]
        return [str(colors)]

    def raincloud(
        self,
        data: Any,
        labels: Sequence[str] | None = None,
        horizontal: bool | None = None,
        *,
        orientation: str | None = None,
        positions: Sequence[float] | None = None,
        colors: Any = None,
        width: float = 0.38,
        box_width: float = 0.10,
        cloud_offset: float = 0.07,
        rain_offset: float = 0.24,
        jitter: float = 0.10,
        cloud_alpha: float | None = None,
        rain_alpha: float = 0.72,
        box_alpha: float = 0.92,
        alpha: float | None = None,
        marker_size: float | None = None,
        point_size: float | None = None,
        show_cloud: bool = True,
        show_box: bool = True,
        show_rain: bool | None = None,
        show_points: bool | None = None,
        show_means: bool = False,
        kde_points: int | None = None,
        gridsize: int | None = None,
        seed: int = 0,
        edgecolor: str | None = None,
        edgewidth: float = 1.0,
    ) -> Axes:
        """Draw a raincloud plot combining half-KDE clouds, compact IQR boxes, and jittered rain.

        Parameters
        ----------
        data : sequence of 1D arrays or mapping
            Sample distributions for each group.
        labels : sequence of str, optional
            Group tick labels.
        horizontal : bool, optional
            Draw horizontal rainclouds when ``True`` (default vertical).
        colors : sequence of str, optional
            Per-group fill colors.
        show_cloud, show_box, show_rain, show_means : bool, optional
            Toggle individual raincloud layers.

        Returns
        -------
        Axes
            This axes for chaining.

        Example
        -------
        >>> fig, ax = plt.subplots()
        >>> ax.raincloud([ctrl, treat], labels=["Control", "Treated"])
        """
        groups, auto_labels = self._normalize_distribution_groups(data)
        n_groups = len(groups)
        eff_labels = (
            [str(lbl) for lbl in labels]
            if labels is not None
            else (auto_labels if auto_labels is not None else None)
        )
        if eff_labels is not None and len(eff_labels) != n_groups:
            raise ValueError(
                f"labels length ({len(eff_labels)}) != number of groups ({n_groups})"
            )
        pos_arr: np.ndarray | None = None
        if positions is not None:
            pos_arr = np.asarray(positions, dtype=np.float64).ravel()
            if pos_arr.size != n_groups:
                raise ValueError(
                    f"positions length ({pos_arr.size}) != number of groups ({n_groups})"
                )

        if orientation is not None:
            eff_horizontal = str(orientation).strip().lower().startswith("h")
        elif horizontal is not None:
            eff_horizontal = bool(horizontal)
        else:
            eff_horizontal = True

        eff_cloud_alpha = (
            float(cloud_alpha)
            if cloud_alpha is not None
            else (float(alpha) if alpha is not None else 0.68)
        )
        eff_marker_size = (
            float(marker_size)
            if marker_size is not None
            else (float(point_size) if point_size is not None else 14.0)
        )
        eff_show_rain = (
            bool(show_rain)
            if show_rain is not None
            else (bool(show_points) if show_points is not None else True)
        )
        eff_kde_points = (
            int(kde_points)
            if kde_points is not None
            else (int(gridsize) if gridsize is not None else 128)
        )
        color_list = self._normalize_color_list(colors)

        self._handle.add_raincloud(
            self._id,
            groups,
            labels=eff_labels,
            horizontal=eff_horizontal,
            width=float(width),
            box_width=float(box_width),
            cloud_offset=float(cloud_offset),
            rain_offset=float(rain_offset),
            jitter=float(jitter),
            cloud_alpha=eff_cloud_alpha,
            rain_alpha=float(rain_alpha),
            box_alpha=float(box_alpha),
            marker_size=eff_marker_size,
            show_cloud=bool(show_cloud),
            show_box=bool(show_box),
            show_rain=eff_show_rain,
            show_means=bool(show_means),
            kde_points=eff_kde_points,
            seed=int(seed),
            positions=pos_arr,
            colors=color_list,
            edgecolor=str(edgecolor) if edgecolor is not None else None,
            edgewidth=float(edgewidth),
        )
        return self

    def sankey(self, flows: Any = None, **kwargs: Any) -> Any:
        """Draw a Sankey flow diagram with cubic-Bezier ribbons and labeled node bars.

        Parameters
        ----------
        flows : sequence of tuples or dict, optional
            Directed flow edges ``(source, target, value)`` or structured flow spec.
        **kwargs : Any
            Node colors, ribbon alpha, pad, and label formatting options.

        Returns
        -------
        Axes or Any
            This axes (or Sankey handle).

        Example
        -------
        >>> fig, ax = plt.subplots()
        >>> ax.sankey([("Solar", "Grid", 40), ("Wind", "Grid", 35), ("Grid", "Homes", 75)])
        """
        from . import extra_plots as _extra_plots

        return _extra_plots.sankey(self, flows, **kwargs)

    def treemap(self, values: Any, **kwargs: Any) -> Axes:
        """Draw a squarified treemap partitioning area proportionally to ``values``.

        Parameters
        ----------
        values : sequence of float
            Positive weights determining each tile's area.
        **kwargs : Any
            Optional ``labels``, ``colors``, ``cmap``, ``pad``, and ``alpha`` options.

        Returns
        -------
        Axes
            This axes for chaining.

        Example
        -------
        >>> fig, ax = plt.subplots()
        >>> ax.treemap([45, 30, 15, 10], labels=["A", "B", "C", "D"])
        """
        from . import extra_plots as _extra_plots

        return _extra_plots.treemap(self, values, **kwargs)

    def ribbon(self, matrix_or_dict: Any, **kwargs: Any) -> Axes:
        """Draw ranked smooth category ribbons or bipartite/alluvial flows."""
        from . import extra_plots as _extra_plots

        return _extra_plots.ribbon(self, matrix_or_dict, **kwargs)

    def parametric(
        self,
        x: Any,
        y: Any = None,
        c: Any = None,
        *,
        color: Any = None,
        values: Any = None,
        labels: Any = None,
        legend: Any = None,
        legend_kw: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> Mappable:
        """Plot a color-graded polyline colored by scalar values `c`, `values`, or explicit `color`."""
        if labels is not None and "label" not in kwargs:
            kwargs["label"] = labels if isinstance(labels, str) else str(labels)
        eff_c = c if c is not None else values
        if color is not None:
            # Handle single color string, single RGB(A) tuple, or list of colors
            if isinstance(color, str):
                kwargs.setdefault("cmap", Colormap([color, color]))
            elif (
                isinstance(color, (tuple, list))
                and len(color) in (3, 4)
                and all(isinstance(v, (int, float, np.number)) for v in color)
            ):
                hx = rgba_to_hex(
                    tuple(float(v) for v in color), include_alpha=(len(color) == 4)
                )
                kwargs.setdefault("cmap", Colormap([hx, hx]))
            elif isinstance(color, (list, tuple, np.ndarray)) and len(color) > 0:
                col_list: list[str] = []
                for item in color:
                    if isinstance(item, str):
                        col_list.append(item)
                    elif isinstance(item, (tuple, list, np.ndarray)) and len(item) in (
                        3,
                        4,
                    ):
                        col_list.append(
                            rgba_to_hex(
                                tuple(float(v) for v in item),
                                include_alpha=(len(item) == 4),
                            )
                        )
                if col_list:
                    kwargs.setdefault("cmap", Colormap(col_list))
                    if eff_c is None:
                        n_pts = len(np.asarray(x).ravel())
                        eff_c = np.linspace(0.0, 1.0, n_pts)
        mappable = _plot_types.parametric(self, x, y, c=eff_c, **kwargs)
        if legend is not None and legend is not False:
            self._maybe_add_guides(mappable, legend=legend, legend_kw=legend_kw)
        return mappable

    def heatmap(self, data: Any, **kwargs: Any) -> Mappable:
        """Draw a 2D matrix heatmap with optional cell value annotations and tick labels.

        Parameters
        ----------
        data : 2D array-like or DataFrame
            Matrix of numeric values to color-map.
        **kwargs : Any
            Optional ``cmap``, ``vmin``, ``vmax``, ``annot``, ``fmt``, ``xticklabels``,
            ``yticklabels``, ``cbar``, and ``linewidths``.

        Returns
        -------
        Mappable
            Color-mapped heatmap handle usable with ``colorbar(...)``.

        Example
        -------
        >>> fig, ax = plt.subplots()
        >>> m = ax.heatmap(corr_matrix, cmap="RdBu_r", annot=True)
        """
        labels_kw = kwargs.pop("labels_kw", None)
        labels_arg = kwargs.get("labels", None)
        annot_arg = kwargs.get("annot", True)
        want_labels = bool(labels_arg) if labels_arg is not None else bool(annot_arg)
        fmt_arg = kwargs.get("fmt", None)
        annot_fs = float(kwargs.get("annot_fontsize", 7.5))
        eff_alpha = float(kwargs.get("alpha", 1.0))
        origin_arg = str(kwargs.get("origin", "lower")).strip().lower()

        call_kw = dict(kwargs)
        if want_labels:
            call_kw["annot"] = False
            call_kw["labels"] = False
        mappable = _plot_types.heatmap(self, data, **call_kw)
        if want_labels:
            arr = np.asarray(data, dtype=np.float64)
            nrows, ncols = arr.shape
            x_centers = np.arange(ncols, dtype=np.float64)
            y_centers = (
                np.arange(nrows, dtype=np.float64)
                if origin_arg == "lower"
                else np.arange(nrows - 1, -1, -1, dtype=np.float64)
            )
            self._annotate_2d_cells(
                arr,
                x_centers,
                y_centers,
                mappable,
                alpha=eff_alpha,
                fmt=fmt_arg,
                default_fontsize=annot_fs,
                labels=labels_arg if labels_arg is not None else True,
                labels_kw=labels_kw,
            )
        return mappable

    def curved_quiver(self, x: Any, y: Any, u: Any, v: Any, **kwargs: Any) -> Any:
        """Draw curved streamline-following vector arrows for a 2D flow field.

        Parameters
        ----------
        x, y : 1D or 2D array-like
            Grid coordinates of the vector field.
        u, v : 2D array-like
            Horizontal and vertical vector components.
        **kwargs : Any
            Optional ``color``, ``cmap``, ``linewidth``, ``density``, and ``arrowsize``.

        Returns
        -------
        Mappable or Axes
            Color-mapped handle or this axes for chaining.

        Example
        -------
        >>> fig, ax = plt.subplots()
        >>> ax.curved_quiver(x, y, u, v, cmap="viridis")
        """
        from . import extra_plots as _extra_plots

        return _extra_plots.curved_quiver(self, x, y, u, v, **kwargs)

    def area(self, x: Any, y: Any = None, y2: Any = 0.0, **kwargs: Any) -> Any:
        """Draw a vertical filled area plot."""
        if "stack" in kwargs and "stacked" not in kwargs:
            kwargs["stacked"] = kwargs.pop("stack")
        kwargs.pop("lw", None)
        kwargs.pop("linewidth", None)
        legend = kwargs.pop("legend", None)
        legend_kw = kwargs.pop("legend_kw", None)
        colorbar = kwargs.pop("colorbar", None)
        colorbar_kw = kwargs.pop("colorbar_kw", None)
        if y is None:
            y = x
            y_probe = np.asarray(y)
            x = np.arange(
                y_probe.shape[0] if y_probe.ndim >= 1 else 1, dtype=np.float64
            )
        res = _plot_types.area(self, x, y, y2=y2, **kwargs)
        if legend is not None or colorbar is not None:
            self._maybe_add_guides(
                res if isinstance(res, Mappable) else None,
                colorbar=colorbar,
                colorbar_kw=colorbar_kw,
                legend=legend,
                legend_kw=legend_kw,
            )
        return res

    def areax(self, y: Any, x: Any = None, x2: Any = 0.0, **kwargs: Any) -> Any:
        """Draw a horizontal filled area plot."""
        if "stack" in kwargs and "stacked" not in kwargs:
            kwargs["stacked"] = kwargs.pop("stack")
        kwargs.pop("lw", None)
        kwargs.pop("linewidth", None)
        legend = kwargs.pop("legend", None)
        legend_kw = kwargs.pop("legend_kw", None)
        colorbar = kwargs.pop("colorbar", None)
        colorbar_kw = kwargs.pop("colorbar_kw", None)
        if x is None:
            x = y
            x_probe = np.asarray(x)
            y = np.arange(
                x_probe.shape[0] if x_probe.ndim >= 1 else 1, dtype=np.float64
            )
        res = _plot_types.areax(self, y, x, x2=x2, **kwargs)
        if legend is not None or colorbar is not None:
            self._maybe_add_guides(
                res if isinstance(res, Mappable) else None,
                colorbar=colorbar,
                colorbar_kw=colorbar_kw,
                legend=legend,
                legend_kw=legend_kw,
            )
        return res

    def hist2d(self, x: Any, y: Any, bins: Any = 25, **kwargs: Any) -> Mappable:
        """Draw a 2D histogram."""
        return _plot_types.hist2d(self, x, y, bins=bins, **kwargs)

    def kde(self, data: Any, **kwargs: Any) -> Axes:
        """Draw a Gaussian kernel density estimate curve."""
        return _plot_types.kde(self, data, **kwargs)

    def radar(
        self, values: Any, labels: Sequence[str] | None = None, **kwargs: Any
    ) -> Axes:
        """Draw a multi-variable radar (spider) chart with closed polygonal spokes.

        Parameters
        ----------
        values : 1D or 2D array-like
            Metric values per axis (rows represent separate series when 2D).
        labels : sequence of str, optional
            Axis spoke labels around the perimeter.
        **kwargs : Any
            Optional ``series_labels``, ``colors``, ``alpha``, ``linewidth``, and ``fill``.

        Returns
        -------
        Axes
            This axes for chaining.

        Example
        -------
        >>> fig, ax = plt.subplots()
        >>> ax.radar([0.9, 0.7, 0.8, 0.6, 0.85], labels=["Speed", "Acc", "Mem", "IO", "UX"])
        """
        from . import extra_plots as _extra_plots

        return _extra_plots.radar(self, values, labels=labels, **kwargs)

    radar_chart = radar
    spider = radar

    def parallel_coords(
        self, data: Any, columns: Sequence[str] | None = None, **kwargs: Any
    ) -> Axes:
        """Draw a parallel coordinates plot across multidimensional numeric features.

        Parameters
        ----------
        data : 2D array-like or DataFrame
            Observations (rows) across features (columns).
        columns : sequence of str, optional
            Axis labels for each parallel vertical column.
        **kwargs : Any
            Optional ``hue``/``colors``, ``alpha``, ``linewidth``, and ``normalize``.

        Returns
        -------
        Axes
            This axes for chaining.

        Example
        -------
        >>> fig, ax = plt.subplots()
        >>> ax.parallel_coords(matrix, columns=["F1", "F2", "F3", "F4"])
        """
        from . import extra_plots as _extra_plots

        return _extra_plots.parallel_coords(self, data, columns=columns, **kwargs)

    parallel_coordinates = parallel_coords

    # ------------------------------------------------------------------
    # Extended UltraPlot 2.7, Statistical, Network, Bio & Geo Plots
    # ------------------------------------------------------------------

    def step(
        self, x: Any, y: Any = None, where: StepWhere = "pre", **kwargs: Any
    ) -> Axes:
        """Plot a piecewise-constant step curve.

        Parameters
        ----------
        x : array-like
            Monotonic x coordinates (or y values when ``y`` is omitted).
        y : array-like, optional
            Y values at each step coordinate.
        where : {"pre", "mid", "post"}, default "pre"
            Where each vertical step transition occurs relative to ``x``.
        **kwargs : Any
            Line styling forwarded to ``plot(...)`` (``color``, ``lw``, ``ls``, ``label``).

        Returns
        -------
        Axes
            This axes for chaining.

        Example
        -------
        >>> fig, ax = plt.subplots()
        >>> ax.step([0, 1, 2, 3], [1, 3, 2, 4], where="post", label="CDF")
        """
        from . import extra_plots as _extra_plots

        return _extra_plots.step(self, x, y=y, where=where, **kwargs)

    def stepx(self, y: Any, x: Any = None, where: str = "pre", **kwargs: Any) -> Axes:
        """Plot an axis-swapped step curve along `y`."""
        from . import extra_plots as _extra_plots

        return _extra_plots.stepx(self, y, x=x, where=where, **kwargs)

    def fill_betweenx(
        self,
        y: Any,
        x1: Any = None,
        x2: Any = 0.0,
        *,
        stack: bool = False,
        stacked: bool = False,
        cycle: Any = None,
        cycle_kw: dict[str, Any] | None = None,
        colorbar: Any = None,
        colorbar_kw: dict[str, Any] | None = None,
        legend: Any = None,
        legend_kw: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> Axes:
        """Fill the horizontal area between curves `(x1, y)` and `(x2, y)`, supporting 2D `stack=True` and guide kwargs."""
        from . import extra_plots as _extra_plots

        eff_fc = kwargs.pop("facecolor", kwargs.pop("fc", None))
        if eff_fc is not None and "color" not in kwargs:
            if (
                isinstance(eff_fc, (tuple, list))
                and len(eff_fc) in (3, 4)
                and all(isinstance(v, (int, float, np.number)) for v in eff_fc)
            ):
                kwargs["color"] = rgba_to_hex(
                    tuple(float(v) for v in eff_fc[:3]), include_alpha=False
                )
                if len(eff_fc) == 4 and "alpha" not in kwargs:
                    kwargs["alpha"] = float(eff_fc[3])
            else:
                kwargs["color"] = eff_fc
        if kwargs.get("alpha") is None and "alpha" in kwargs:
            kwargs["alpha"] = 0.35

        raw_x1 = x1
        if raw_x1 is None:
            raw_x1 = y
            probe = np.asarray(raw_x1)
            n_y = probe.shape[0] if probe.ndim >= 1 else 1
            y = np.arange(n_y, dtype=np.float64)

        x1_probe = np.asarray(raw_x1)
        is_stacked = bool(stack or stacked)
        if x1_probe.ndim == 2:
            y_num, y_cats, y_dt = to_numeric_or_categorical(y)
            self._apply_auto_axis_types(None, y_cats, False, y_dt)
            x_2d = np.asarray(x1_probe, dtype=np.float64)
            mat = (
                x_2d
                if x_2d.shape[0] == y_num.size
                else (x_2d.T if x_2d.shape[1] == y_num.size else x_2d)
            )
            n_cols = mat.shape[1]
            call_colors = self._resolve_call_cycle(cycle, cycle_kw)
            colors_arg = kwargs.pop("colors", None)
            color_arg = kwargs.pop("color", None)
            if call_colors is None and colors_arg is not None:
                call_colors = (
                    [colors_arg]
                    if isinstance(colors_arg, str)
                    else [str(c) for c in colors_arg]
                )
            if call_colors is None and isinstance(color_arg, (list, tuple)):
                call_colors = [str(c) for c in color_arg]
            if call_colors is None:
                cyc = Cycle(rc["cycle"])
                call_colors = [cyc.color_at(i) for i in range(max(1, n_cols))]

            eff_label = kwargs.pop("labels", kwargs.pop("label", None))
            if isinstance(eff_label, (list, tuple)):
                col_labels = [str(l) if l is not None else None for l in eff_label]
            elif hasattr(raw_x1, "columns") and eff_label is None:
                col_labels = [str(c) for c in raw_x1.columns]
            else:
                col_labels = [
                    str(eff_label) if (eff_label is not None and i == 0) else None
                    for i in range(n_cols)
                ]

            if np.isscalar(x2):
                base = np.full(y_num.size, float(x2), dtype=np.float64)
            else:
                x2_num, _, _ = to_numeric_or_categorical(x2)
                base = np.broadcast_to(
                    np.asarray(x2_num, dtype=np.float64), (y_num.size,)
                ).copy()

            cum = base.copy()
            single_color = color_arg if isinstance(color_arg, str) else None
            for col_idx in range(n_cols):
                col_vals = mat[:, col_idx]
                if is_stacked:
                    x_low = cum.copy()
                    cum = cum + col_vals
                    x_high = cum.copy()
                else:
                    x_low = base
                    x_high = col_vals
                col_color = (
                    single_color
                    if single_color is not None
                    else call_colors[col_idx % len(call_colors)]
                )
                col_lbl = col_labels[col_idx] if col_idx < len(col_labels) else None
                _extra_plots.fill_betweenx(
                    self,
                    y_num,
                    x_high,
                    x2=x_low,
                    color=col_color,
                    label=col_lbl,
                    **kwargs,
                )
            self._maybe_add_guides(
                None,
                colorbar=colorbar,
                colorbar_kw=colorbar_kw,
                legend=legend,
                legend_kw=legend_kw,
            )
            return self

        _extra_plots.fill_betweenx(self, y, raw_x1, x2=x2, **kwargs)
        self._maybe_add_guides(
            None,
            colorbar=colorbar,
            colorbar_kw=colorbar_kw,
            legend=legend,
            legend_kw=legend_kw,
        )
        return self

    def hlines(self, y: Any, xmin: Any, xmax: Any, **kwargs: Any) -> Axes:
        """Draw horizontal line segments at `y` from `xmin` to `xmax`."""
        from . import extra_plots as _extra_plots

        return _extra_plots.hlines(self, y, xmin, xmax, **kwargs)

    def vlines(self, x: Any, ymin: Any, ymax: Any, **kwargs: Any) -> Axes:
        """Draw vertical line segments at `x` from `ymin` to `ymax`."""
        from . import extra_plots as _extra_plots

        return _extra_plots.vlines(self, x, ymin, ymax, **kwargs)

    def lollipop(self, x: Any, y: Any = None, **kwargs: Any) -> Axes:
        """Draw a vertical lollipop chart."""
        from . import extra_plots as _extra_plots

        return _extra_plots.lollipop(self, x, y=y, **kwargs)

    def lollipoph(self, y: Any, x: Any = None, **kwargs: Any) -> Axes:
        """Draw a horizontal lollipop chart."""
        from . import extra_plots as _extra_plots

        return _extra_plots.lollipoph(self, y, x=x, **kwargs)

    def beeswarm(self, *args: Any, **kwargs: Any) -> Axes:
        """Draw a non-overlapping categorical beeswarm scatter plot.

        Parameters
        ----------
        *args : array-like
            Sequence of 1D group arrays (or use ``data=``, ``x=``, ``y=``, ``hue=``).
        **kwargs : Any
            Optional ``labels``, ``colors``, ``s``/``size``, ``alpha``, and ``horizontal``.

        Returns
        -------
        Axes
            This axes for chaining.

        Example
        -------
        >>> fig, ax = plt.subplots()
        >>> ax.beeswarm([g1, g2, g3], labels=["Ctrl", "Low", "High"])
        """
        from . import extra_plots as _extra_plots

        return _extra_plots.beeswarm(self, *args, **kwargs)

    def volcano(
        self,
        log2fc: Any,
        pvalues: Any,
        labels: Any = None,
        *,
        fc_thresh: float = 1.0,
        p_thresh: float = 0.05,
        top_n_labels: int = 10,
        up_color: Any = None,
        down_color: Any = None,
        ns_color: Any = None,
        marker_size: float = 22.0,
        ns_marker_size: float = 14.0,
        alpha: float = 0.88,
        ns_alpha: float = 0.50,
        show_thresholds: bool = True,
        label_fontsize: float = 7.5,
        up_label: str = "Up",
        down_label: str = "Down",
        ns_label: str = "NS",
        legend: Any = None,
        legend_kw: dict[str, Any] | None = None,
    ) -> Axes:
        """Draw a differential-expression volcano plot (``log2fc`` vs ``-log10(pvalues)``).

        Parameters
        ----------
        log2fc : array-like
            Log2 fold-change values for each feature/gene.
        pvalues : array-like
            Statistical p-values (plotted as ``-log10(p)`` on the y-axis).
        labels : sequence of str, optional
            Feature names; the top ``top_n_labels`` significant hits are annotated.
        fc_thresh : float, default 1.0
            Absolute fold-change significance cutoff.
        p_thresh : float, default 0.05
            P-value significance threshold.

        Returns
        -------
        Axes
            This axes for chaining.

        Example
        -------
        >>> fig, ax = plt.subplots()
        >>> ax.volcano(log2fc, pvals, labels=genes, fc_thresh=1.0, p_thresh=0.05)
        """
        lbl_list = [str(s) for s in labels] if labels is not None else None
        self._handle.add_volcano(
            self._id,
            log2fc,
            pvalues,
            labels=lbl_list,
            fc_thresh=float(fc_thresh),
            p_thresh=float(p_thresh),
            top_n_labels=int(top_n_labels),
            up_color=_coerce_single_color(up_color),
            down_color=_coerce_single_color(down_color),
            ns_color=_coerce_single_color(ns_color),
            marker_size=float(marker_size),
            ns_marker_size=float(ns_marker_size),
            alpha=float(alpha),
            ns_alpha=float(ns_alpha),
            show_thresholds=bool(show_thresholds),
            label_fontsize=float(label_fontsize),
            up_label=str(up_label),
            down_label=str(down_label),
            ns_label=str(ns_label),
        )
        if legend is not None and legend is not False:
            self._maybe_add_guides(None, legend=legend, legend_kw=legend_kw)
        return self

    def forest(
        self,
        labels: Any,
        estimates: Any,
        ci_low: Any,
        ci_high: Any,
        *,
        weights: Any = None,
        is_summary: Any = None,
        null_value: float = 0.0,
        show_null_line: bool = True,
        show_ci_text: bool = True,
        decimals: int = 2,
        show_pooled: bool = False,
        pooled_label: str = "Overall",
        pooled_override: tuple[float, float, float] | None = None,
        color: Any = None,
        summary_color: Any = None,
        min_marker_size: float = 24.0,
        max_marker_size: float = 120.0,
        whisker_linewidth: float = 1.3,
        capsize: float = 3.0,
        fontsize: float = 8.0,
        xlabel: str | None = None,
    ) -> Axes:
        """Draw a meta-analysis / effect-size forest plot with CI whiskers and weight-scaled squares.

        Parameters
        ----------
        labels : sequence of str
            Study or model labels listed along the y-axis.
        estimates, ci_low, ci_high : array-like
            Point estimates and lower/upper confidence interval bounds.
        weights : array-like, optional
            Optional study weights scaling square marker sizes.
        null_value : float, default 0.0
            Vertical reference line value (e.g. ``0.0`` for mean diff, ``1.0`` for odds ratio).
        show_pooled : bool, default False
            Compute and draw an inverse-variance pooled summary diamond.

        Returns
        -------
        Axes
            This axes for chaining.

        Example
        -------
        >>> fig, ax = plt.subplots()
        >>> ax.forest(["S1", "S2"], [0.4, 0.8], [0.1, 0.4], [0.7, 1.2], show_pooled=True)
        """
        lbl_list = [str(s) for s in labels]
        summary_flags = (
            [bool(v) for v in is_summary] if is_summary is not None else None
        )
        pooled_tup = (
            (
                float(pooled_override[0]),
                float(pooled_override[1]),
                float(pooled_override[2]),
            )
            if pooled_override is not None
            else None
        )
        self._handle.add_forest(
            self._id,
            lbl_list,
            estimates,
            ci_low,
            ci_high,
            weights=weights,
            is_summary=summary_flags,
            null_value=float(null_value),
            show_null_line=bool(show_null_line),
            show_ci_text=bool(show_ci_text),
            decimals=int(decimals),
            show_pooled=bool(show_pooled),
            pooled_label=str(pooled_label),
            pooled_override=pooled_tup,
            color=_coerce_single_color(color),
            summary_color=_coerce_single_color(summary_color),
            min_marker_size=float(min_marker_size),
            max_marker_size=float(max_marker_size),
            whisker_linewidth=float(whisker_linewidth),
            capsize=float(capsize),
            fontsize=float(fontsize),
            xlabel=str(xlabel) if xlabel is not None else None,
        )
        return self

    def qqplot(
        self,
        samples: Any,
        *,
        quartile_line: bool = True,
        show_ci: bool = True,
        ci_level: float = 0.95,
        point_color: Any = None,
        line_color: Any = None,
        band_color: Any = None,
        marker_size: float = 20.0,
        linewidth: float = 1.4,
        alpha: float = 0.82,
        band_alpha: float = 0.18,
        legend: Any = None,
        legend_kw: dict[str, Any] | None = None,
    ) -> Axes:
        """Draw a Normal Q-Q plot with reference line and pointwise confidence envelope.

        Parameters
        ----------
        samples : array-like
            1D empirical sample observations.
        quartile_line : bool, default True
            Fit reference line through Q1/Q3 quartiles (OLS fit when ``False``).
        show_ci : bool, default True
            Shade the pointwise normal-order confidence band.
        ci_level : float, default 0.95
            Confidence level for the shaded envelope.

        Returns
        -------
        Axes
            This axes for chaining.

        Example
        -------
        >>> fig, ax = plt.subplots()
        >>> ax.qqplot(residuals, ci_level=0.95)
        """
        self._handle.add_qqplot(
            self._id,
            samples,
            quartile_line=bool(quartile_line),
            show_ci=bool(show_ci),
            ci_level=float(ci_level),
            point_color=_coerce_single_color(point_color),
            line_color=_coerce_single_color(line_color),
            band_color=_coerce_single_color(band_color),
            marker_size=float(marker_size),
            linewidth=float(linewidth),
            alpha=float(alpha),
            band_alpha=float(band_alpha),
        )
        if legend is not None and legend is not False:
            self._maybe_add_guides(None, legend=legend, legend_kw=legend_kw)
        return self

    def bland_altman(
        self,
        m1: Any,
        m2: Any,
        *,
        loa_sd: float = 1.96,
        show_band: bool = True,
        show_annotations: bool = True,
        decimals: int = 2,
        point_color: Any = None,
        mean_color: Any = None,
        loa_color: Any = None,
        band_color: Any = None,
        marker_size: float = 24.0,
        alpha: float = 0.80,
        band_alpha: float = 0.10,
        fontsize: float = 7.8,
        legend: Any = None,
        legend_kw: dict[str, Any] | None = None,
    ) -> Axes:
        """Draw a Bland-Altman method-agreement plot (``(m1 + m2) / 2`` vs ``m1 - m2``).

        Parameters
        ----------
        m1, m2 : array-like
            Paired measurements from two instruments or methods.
        loa_sd : float, default 1.96
            Standard-deviation multiplier for upper/lower limits of agreement.
        show_band, show_annotations : bool, default True
            Shade the limits-of-agreement band and annotate bias/LoA values.

        Returns
        -------
        Axes
            This axes for chaining.

        Example
        -------
        >>> fig, ax = plt.subplots()
        >>> ax.bland_altman(method_a, method_b, loa_sd=1.96)
        """
        self._handle.add_bland_altman(
            self._id,
            m1,
            m2,
            loa_sd=float(loa_sd),
            show_band=bool(show_band),
            show_annotations=bool(show_annotations),
            decimals=int(decimals),
            point_color=_coerce_single_color(point_color),
            mean_color=_coerce_single_color(mean_color),
            loa_color=_coerce_single_color(loa_color),
            band_color=_coerce_single_color(band_color),
            marker_size=float(marker_size),
            alpha=float(alpha),
            band_alpha=float(band_alpha),
            fontsize=float(fontsize),
        )
        if legend is not None and legend is not False:
            self._maybe_add_guides(None, legend=legend, legend_kw=legend_kw)
        return self

    def fixed_points(
        self,
        x: Any,
        y: Any,
        stability: StabilityKind | Sequence[StabilityKind] | Any,
        *,
        labels: Sequence[str | None] | None = None,
        color: Any = None,
        bifurcation_color: Any = None,
        s: float = 48.0,
        size: float | None = None,
        edgewidth: float = 1.6,
        fontsize: float = 8.5,
        show_legend: bool | None = None,
        stable_label: str = "Stable",
        unstable_label: str = "Unstable",
        saddle_label: str = "Saddle / half-stable",
        bifurcation_label: str = "Bifurcation",
        zorder: int | None = None,
        legend: Any = None,
        legend_kw: dict[str, Any] | None = None,
    ) -> Axes:
        """Plot Strogatz-style equilibrium and bifurcation markers on a phase portrait.

        Parameters
        ----------
        x, y : array-like
            Equilibrium point coordinates.
        stability : sequence of {"stable", "unstable", "saddle", "bifurcation"}
            Stability classification drawn as filled circle, open circle, half-filled
            circle, or diamond respectively.
        labels : sequence of str or None, optional
            Optional inline point labels.
        s : float, default 48.0
            Marker area in ``pt**2``.

        Returns
        -------
        Axes
            This axes for chaining.

        Example
        -------
        >>> fig, ax = plt.subplots()
        >>> ax.fixed_points([-1, 0, 1], [0, 0, 0], ["stable", "unstable", "stable"])
        """
        eff_size = float(size) if size is not None else float(s)
        want_legend = legend is not None and legend is not False
        eff_show_legend = (
            bool(show_legend) if show_legend is not None else bool(want_legend)
        )
        lbl_list = (
            [None if item is None else str(item) for item in labels]
            if labels is not None
            else None
        )
        self._handle.add_fixed_points(
            self._id,
            x,
            y,
            stability,
            labels=lbl_list,
            color=_coerce_single_color(color),
            bifurcation_color=_coerce_single_color(bifurcation_color),
            marker_size=eff_size,
            edge_width=float(edgewidth),
            label_fontsize=float(fontsize),
            show_legend=eff_show_legend,
            stable_label=str(stable_label),
            unstable_label=str(unstable_label),
            saddle_label=str(saddle_label),
            bifurcation_label=str(bifurcation_label),
            zorder=int(zorder) if zorder is not None else None,
        )
        if want_legend:
            self._maybe_add_guides(None, legend=legend, legend_kw=legend_kw)
        return self

    equilibria = fixed_points

    def bifurcation(
        self,
        x: Any,
        y: Any,
        stable: Any,
        *,
        color: Any = None,
        unstable_color: Any = None,
        lw: float = 2.0,
        linewidth: float | None = None,
        unstable_ls: str = "--",
        unstable_linestyle: str | None = None,
        mark_bifurcations: bool = True,
        bifurcation_color: Any = None,
        bifurcation_size: float = 48.0,
        label: str | None = None,
        stable_label: str | None = "Stable",
        unstable_label: str | None = "Unstable",
        alpha: float = 1.0,
        zorder: int | None = None,
        legend: Any = None,
        legend_kw: dict[str, Any] | None = None,
    ) -> Axes:
        """Plot a bifurcation diagram branch split into solid (stable) and dashed (unstable) curves.

        Parameters
        ----------
        x : array-like
            Control / bifurcation parameter values.
        y : array-like
            Equilibrium branch values along ``x``.
        stable : array-like of bool
            Boolean mask indicating stable (solid) vs unstable (dashed) segments.
        mark_bifurcations : bool, default True
            Automatically highlight stability-change transitions with diamond markers.

        Returns
        -------
        Axes
            This axes for chaining.

        Example
        -------
        >>> fig, ax = plt.subplots()
        >>> ax.bifurcation(r, x_star, stable=(r < 0))
        """
        eff_lw = float(linewidth) if linewidth is not None else float(lw)
        eff_uls = (
            str(unstable_linestyle)
            if unstable_linestyle is not None
            else str(unstable_ls)
        )
        eff_stable_label = (
            str(label)
            if (label is not None and stable_label == "Stable")
            else (str(stable_label) if stable_label is not None else None)
        )
        eff_unstable_label = str(unstable_label) if unstable_label is not None else None
        self._handle.add_bifurcation(
            self._id,
            x,
            y,
            stable,
            color=_coerce_single_color(color),
            unstable_color=_coerce_single_color(unstable_color),
            linewidth=eff_lw,
            unstable_linestyle=eff_uls,
            mark_bifurcations=bool(mark_bifurcations),
            bifurcation_color=_coerce_single_color(bifurcation_color),
            bifurcation_size=float(bifurcation_size),
            stable_label=eff_stable_label,
            unstable_label=eff_unstable_label,
            alpha=float(alpha),
            zorder=int(zorder) if zorder is not None else None,
        )
        if legend is not None and legend is not False:
            self._maybe_add_guides(None, legend=legend, legend_kw=legend_kw)
        return self

    def trajectory(
        self,
        x: Any,
        y: Any,
        *,
        color: Any = None,
        lw: float = 1.6,
        linewidth: float | None = None,
        ls: str = "-",
        linestyle: str | None = None,
        alpha: float = 0.9,
        arrows: int = 3,
        n_arrows: int | None = None,
        arrow_positions: Any = None,
        arrow_size: float = 7.0,
        start_marker: bool = False,
        end_marker: bool = False,
        label: str | None = None,
        zorder: int | None = None,
        legend: Any = None,
        legend_kw: dict[str, Any] | None = None,
    ) -> Axes:
        """Plot a NaN-safe phase-space trajectory with arc-length-spaced directional arrows.

        Parameters
        ----------
        x, y : array-like
            Ordered state-space trajectory coordinates (NaNs split discontinuous segments).
        arrows : int, default 3
            Number of evenly spaced directional arrowheads along the curve.
        start_marker, end_marker : bool, default False
            Mark the initial and/or terminal point of the trajectory.
        color, lw, ls, label : Any, optional
            Line styling and legend label.

        Returns
        -------
        Axes
            This axes for chaining.

        Example
        -------
        >>> fig, ax = plt.subplots()
        >>> ax.trajectory(x_t, y_t, arrows=4, start_marker=True)
        """
        eff_lw = float(linewidth) if linewidth is not None else float(lw)
        eff_ls = str(linestyle) if linestyle is not None else str(ls)
        eff_n_arrows = int(n_arrows) if n_arrows is not None else int(arrows)
        self._handle.add_trajectory(
            self._id,
            x,
            y,
            color=_coerce_single_color(color),
            linewidth=eff_lw,
            linestyle=eff_ls,
            alpha=float(alpha),
            n_arrows=eff_n_arrows,
            arrow_positions=arrow_positions,
            arrow_size=float(arrow_size),
            start_marker=bool(start_marker),
            end_marker=bool(end_marker),
            label=str(label) if label is not None else None,
            zorder=int(zorder) if zorder is not None else None,
        )
        if legend is not None and legend is not False:
            self._maybe_add_guides(None, legend=legend, legend_kw=legend_kw)
        return self

    def ridgeline(
        self,
        data: Any,
        labels: Sequence[str] | None = None,
        overlap: float = 1.5,
        *,
        bandwidth: float | None = None,
        bw: float | None = None,
        show_medians: bool = False,
        cmap: Any = None,
        colors: Any = None,
        facecolor: Any = None,
        fc: Any = None,
        color: Any = None,
        alpha: float = 0.85,
        edgecolor: Any = None,
        ec: Any = None,
        linewidth: float = 1.1,
        lw: float | None = None,
        kde_points: int = 160,
        points: int | None = None,
        normalize_each: bool = True,
        baseline_step: float = 1.0,
        positions: Sequence[float] | None = None,
        **kwargs: Any,
    ) -> list[Any]:
        """Draw a stacked overlapping KDE ridgeline (joy) plot.

        Parameters
        ----------
        data : sequence of 1D arrays or mapping
            Sample arrays for each stacked ridge.
        labels : sequence of str, optional
            Labels along the vertical ridge axis.
        overlap : float, default 1.5
            Vertical peak height relative to baseline spacing (values > 1 overlap).
        cmap, colors, alpha : Any, optional
            Colormap or explicit per-ridge fill colors and opacity.
        show_medians : bool, default False
            Draw vertical median ticks inside each density curve.

        Returns
        -------
        list[Any]
            Handles for the rendered ridge curves.

        Example
        -------
        >>> fig, ax = plt.subplots()
        >>> ax.ridgeline([s1, s2, s3], labels=["Jan", "Feb", "Mar"], overlap=1.6)
        """
        legacy_keys = (
            "hist",
            "bins",
            "histtype",
            "horizontal",
            "height",
            "fill",
            "linestyle",
            "ls",
            "bw_method",
            "kde_kw",
            "hist_kw",
            "norm",
            "vmin",
            "vmax",
            "colorbar",
            "colorbar_kw",
        )
        if any(kwargs.get(k) is not None for k in legacy_keys):
            from . import extra_plots as _extra_plots

            return _extra_plots.ridgeline(
                self,
                data,
                labels=labels,
                overlap=overlap,
                colors=colors,
                alpha=alpha,
                edgecolor=edgecolor if edgecolor is not None else "#22252A",
                linewidth=linewidth,
                bw=bandwidth if bandwidth is not None else bw,
                cmap=cmap,
                facecolor=facecolor,
                fc=fc,
                ec=ec,
                lw=lw,
                color=color,
                positions=positions,
                points=points if points is not None else kde_points,
                **kwargs,
            )

        groups, auto_labels = self._normalize_distribution_groups(data)
        n_groups = len(groups)
        eff_labels = (
            [str(lbl) for lbl in labels]
            if labels is not None
            else (auto_labels if auto_labels is not None else None)
        )
        if eff_labels is not None and len(eff_labels) != n_groups:
            raise ValueError(
                f"Number of labels ({len(eff_labels)}) must match number of distributions ({n_groups})"
            )
        if n_groups == 0 or not any(np.any(np.isfinite(g)) for g in groups):
            raise ValueError("No valid distributions to plot")

        pos_arr: np.ndarray | None = None
        if positions is not None:
            pos_arr = np.asarray(positions, dtype=np.float64).ravel()
            if pos_arr.size != n_groups:
                raise ValueError(
                    f"Number of positions ({pos_arr.size}) must match number of distributions ({n_groups})"
                )

        eff_bw = bandwidth if bandwidth is not None else bw
        eff_ec = edgecolor if ec is None else ec
        eff_lw = float(lw) if lw is not None else float(linewidth)
        eff_pts = int(points) if points is not None else int(kde_points)

        eff_colors_raw = (
            facecolor
            if facecolor is not None
            else (fc if fc is not None else (colors if colors is not None else color))
        )
        color_list = self._normalize_color_list(eff_colors_raw)

        cmap_name: str | None = None
        if cmap is not None:
            if isinstance(cmap, Colormap):
                cmap_name = cmap.to_plotato_name()
            else:
                cmap_name = resolve_cmap_name(str(cmap))

        self._handle.add_ridgeline(
            self._id,
            groups,
            labels=eff_labels,
            overlap=float(overlap),
            bandwidth=float(eff_bw) if eff_bw is not None else None,
            show_medians=bool(show_medians),
            cmap=cmap_name,
            colors=color_list,
            alpha=float(alpha),
            edgecolor=str(eff_ec) if eff_ec is not None else None,
            linewidth=eff_lw,
            kde_points=eff_pts,
            normalize_each=bool(normalize_each),
            baseline_step=float(baseline_step),
            positions=pos_arr,
        )
        return [
            {
                "axes": self,
                "index": i,
                "label": eff_labels[i] if eff_labels is not None else "",
            }
            for i in range(n_groups)
        ]

    joyplot = ridgeline

    def ridgelineh(self, dataset: Any, **kwargs: Any) -> Axes:
        """Draw a horizontal overlapping KDE ridgeline plot."""
        from . import extra_plots as _extra_plots

        return _extra_plots.ridgelineh(self, dataset, **kwargs)

    def bxp(self, bxpstats: Any, **kwargs: Any) -> Axes:
        """Draw box-and-whisker plots from precomputed summary statistics dicts."""
        from . import extra_plots as _extra_plots

        return _extra_plots.bxp(self, bxpstats, **kwargs)

    def spy(self, Z: Any, **kwargs: Any) -> Axes:
        """Plot the sparsity pattern of a 2D matrix."""
        from . import extra_plots as _extra_plots

        return _extra_plots.spy(self, Z, **kwargs)

    def matshow(self, Z: Any, **kwargs: Any) -> Mappable:
        """Display a 2D matrix as a raster with top-down origin and equal aspect."""
        from . import extra_plots as _extra_plots

        return _extra_plots.matshow(self, Z, **kwargs)

    def chord(self, matrix: Any, **kwargs: Any) -> Axes:
        """Draw a circular chord diagram showing weighted flows between nodes.

        Parameters
        ----------
        matrix : 2D square array-like
            ``(N, N)`` non-negative flow or interaction matrix.
        **kwargs : Any
            Optional ``labels``, ``colors``, ``cmap``, ``alpha``, and ``pad_deg``.

        Returns
        -------
        Axes
            This axes for chaining.

        Example
        -------
        >>> fig, ax = plt.subplots()
        >>> ax.chord([[0, 5, 2], [3, 0, 4], [1, 6, 0]], labels=["A", "B", "C"])
        """
        from . import extra_plots as _extra_plots

        return _extra_plots.chord(self, matrix, **kwargs)

    chord_diagram = chord

    def graph(self, edges_or_adj: Any, **kwargs: Any) -> Axes:
        """Draw a network graph with spring, circular, or spectral layout."""
        from . import extra_plots as _extra_plots

        return _extra_plots.graph(self, edges_or_adj, **kwargs)

    def phylogeny(self, tree: Any, **kwargs: Any) -> Axes:
        """Draw a phylogenetic tree from a Newick string or nested dict."""
        from . import extra_plots as _extra_plots

        return _extra_plots.phylogeny(self, tree, **kwargs)

    def circos(self, chromosomes: Any, **kwargs: Any) -> Any:
        """Render a circular genomic Circos ideogram with concentric tracks and synteny ribbons."""
        use_legacy = any(k in kwargs for k in ("links", "colors", "fontsize"))
        if not use_legacy and "tracks" in kwargs and kwargs["tracks"] is not None:
            for trk in kwargs["tracks"]:
                if not isinstance(trk, Mapping):
                    continue
                tkind = str(trk.get("kind", trk.get("type", ""))).strip().lower()
                if tkind in ("bed", "heatmap", "chord"):
                    use_legacy = True
                    break
                raw_data = trk.get("data")
                if isinstance(raw_data, (list, tuple)) and raw_data:
                    first = raw_data[0]
                    if (
                        isinstance(first, (list, tuple))
                        and len(first) >= 4
                        and isinstance(first[3], (int, float, np.number))
                        and not isinstance(first[3], bool)
                    ):
                        use_legacy = True
                        break
        if use_legacy:
            from . import extra_plots as _extra_plots

            return _extra_plots.circos(self, chromosomes, **kwargs)
        from .bio import cytometry_circos as _cytometry_circos

        return _cytometry_circos.circos(self, chromosomes, **kwargs)

    def circos_bed(self, sectors: Any, bed_records: Any, **kwargs: Any) -> Axes:
        """Draw a Circos plot with genomic BED interval tracks."""
        from . import extra_plots as _extra_plots

        return _extra_plots.circos_bed(self, sectors, bed_records, **kwargs)

    def bed(self, bed_records: Any, **kwargs: Any) -> Axes:
        """Draw a linear genomic BED interval track."""
        from . import extra_plots as _extra_plots

        return _extra_plots.bed(self, bed_records, **kwargs)

    def choropleth(
        self,
        geometries: Any,
        values: Any = None,
        **kwargs: Any,
    ) -> Mappable:
        """Draw color-mapped geographic polygons on Cartesian or projected geo axes.

        Supports pure-Rust Natural Earth 110m country choropleths (``country=True``),
        pure-Rust GeoJSON choropleths (GeoJSON string/path + property name),
        GeoDataFrames, and raw polygon rings.

        Parameters
        ----------
        geometries : Mapping, str, Path, GeoDataFrame, or sequence of polygon specs
            Country value mapping/codes (with ``country=True``), GeoJSON string/path,
            GeoDataFrame, or polygon rings.
        values : array-like or str, optional
            Scalar values per geometry, a GeoJSON/GeoDataFrame property name, or
            omitted when ``geometries`` is a country-to-value mapping.
        **kwargs : Any
            Optional ``country``, ``cmap``, ``vmin``, ``vmax``, ``edgecolor``,
            ``edgewidth``, ``alpha``, ``missing_kw``, ``colorbar``, ``colorbar_kw``,
            ``label``, and ``zorder``.

        Returns
        -------
        Mappable
            Color-mapped handle usable with ``colorbar(...)``.

        Example
        -------
        >>> fig, ax = plt.subplots(proj="robinson")
        >>> m = ax.choropleth({"USA": 82, "FRA": 74, "NOR": 91}, country=True, cmap="Viridis")
        """
        from . import extra_plots as _extra_plots

        return _extra_plots.choropleth(self, geometries, values, **kwargs)

    def geo_raster(
        self,
        data: Any,
        *,
        extent: Sequence[float] | None = None,
        lon: Any = None,
        lat: Any = None,
        crs: Any = None,
        affine: Sequence[float] | None = None,
        cmap: Any = "Viridis",
        vmin: float | None = None,
        vmax: float | None = None,
        interp: str = "bilinear",
        nodata: float | None = None,
        out_shape: tuple[int, int] = (256, 512),
        alpha: float = 1.0,
        colorbar: Any = False,
        colorbar_kw: dict[str, Any] | None = None,
        label: str | None = None,
        zorder: int | None = None,
        **kwargs: Any,
    ) -> Mappable:
        """Reproject and display a geospatial raster across all 51 built-in projections.

        Accepts a 2D scalar NumPy array, 3D RGB/RGBA NumPy array, ``xarray.DataArray``
        (with automatic lon/lat coordinate, CRS/CF ``grid_mapping``, and nodata detection),
        or a path to a ``.tif``/``.tiff`` GeoTIFF file. Outside-projection, outside-limb,
        and nodata pixels render 100% transparently across SVG, PDF, CPU PNG, and WGPU.

        Parameters
        ----------
        data : 2D/3D array-like, xarray.DataArray, or str/Path
            Scalar raster ``(nrows, ncols)``, RGB/RGBA raster ``(nrows, ncols, 3|4)``,
            ``xarray.DataArray``, or path to a GeoTIFF file.
        extent : tuple of 4 floats, optional
            Source raster bounds ``(xmin, xmax, ymin, ymax)`` in source CRS units
            (degrees for geographic CRS; meters for projected CRS such as UTM, Web
            Mercator, or Polar Stereographic). Supports both ``[-180, 180]`` and
            ``[0, 360]`` longitudes and descending latitude rows.
        lon, lat : 1D array-like, optional
            1D x/longitude and y/latitude coordinate center arrays (in source CRS units)
            used to infer ``extent`` and north-up row orientation when ``extent`` is omitted.
        crs : str, Mapping, or CRS-like, optional
            Source Coordinate Reference System (e.g. ``"EPSG:4326"``, ``"EPSG:32631"``,
            ``"EPSG:3857"``, ``"EPSG:3413"``, ``"EPSG:3031"``, WKT, PROJ4, CF dict, or
            ``pyproj.CRS``). Overrides any CRS embedded in a GeoTIFF or ``xarray.DataArray``.
            Built-in CRSs run single-pass in pure Rust; exotic CRSs use ``pyproj`` when installed.
        affine : sequence of 6 floats, optional
            6-element GDAL/GeoTIFF affine geotransform
            ``[origin_x, px_x, rot_x, origin_y, rot_y, px_y]`` in source CRS units
            (mapping pixel corner ``(col, row)`` via
            ``x = origin_x + col*px_x + row*rot_x``, ``y = origin_y + col*rot_y + row*px_y``).
            Handles north-up, south-up, westward, and rotated/sheared rasters directly.
        cmap : str or Colormap, default "Viridis"
            Colormap applied to scalar rasters.
        vmin, vmax : float, optional
            Explicit normalization limits for scalar rasters.
        interp : {"bilinear", "nearest"}, default "bilinear"
            Resampling kernel used by the pure-Rust inverse-projection reprojector.
        nodata : float, optional
            Sentinel nodata value masked to transparent alongside ``NaN``/``Inf``.
        out_shape : tuple of (int, int), default (256, 512)
            Output projected raster resolution ``(out_rows, out_cols)``.
        alpha : float, default 1.0
            Global raster opacity in ``[0, 1]``.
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

        Example
        -------
        >>> fig, ax = plt.subplots(proj="robinson")
        >>> m = ax.geo_raster(grid, extent=(-180, 180, -90, 90), cmap="Viridis")
        >>> ax.colorbar(m)
        """
        import os

        from . import geo_io as _geo_io

        auto_cbar_label: str | None = None
        detected_extent: tuple[float, float, float, float] | None = None
        detected_nodata: float | None = None
        detected_crs: Any = None
        detected_source_crs: str | None = None
        detected_affine: list[float] | None = None
        detected_rotated = False

        band = kwargs.pop("band", None)
        prefer_rasterio = kwargs.pop("prefer_rasterio", True)

        if isinstance(data, (str, os.PathLike)):
            arr, detected_extent, meta = _geo_io.load_geotiff(
                data,
                band=band,
                prefer_rasterio=bool(prefer_rasterio),
                allow_projected=True,
            )
            detected_nodata = meta.get("nodata")
            detected_crs = meta.get("crs")
            detected_source_crs = meta.get("source_crs")
            detected_rotated = bool(meta.get("is_rotated", False))
            if detected_rotated and meta.get("affine") is not None:
                detected_affine = [float(v) for v in meta["affine"]]
        elif _geo_io._is_xarray_dataarray(data):
            meta_xr = _geo_io.detect_xarray_geo_metadata(
                data,
                orient_lon=(lon is None),
                orient_lat=(lat is None),
                crs=crs,
                affine=affine,
            )
            arr = meta_xr["data"]
            detected_extent = meta_xr["extent"]
            detected_nodata = meta_xr["nodata"]
            detected_crs = meta_xr["crs"]
            detected_source_crs = meta_xr.get("source_crs")
            detected_rotated = bool(meta_xr.get("is_rotated", False))
            if detected_rotated and meta_xr.get("affine") is not None:
                detected_affine = [float(v) for v in meta_xr["affine"]]
            auto_cbar_label = _format_xarray_label(data)
        else:
            arr = np.asarray(data)

        if arr.ndim not in (2, 3):
            raise ValueError(
                f"geo_raster() expects a 2D scalar or 3D RGB/RGBA array, got {arr.ndim}D"
            )

        eff_crs = crs if crs is not None else detected_crs
        eff_is_geo = _geo_io._is_geographic_crs(eff_crs)
        if crs is not None:
            eff_source_crs = _geo_io.parse_builtin_crs(crs)
        elif eff_crs is not None:
            eff_source_crs = (
                detected_source_crs
                if detected_source_crs is not None
                else _geo_io.parse_builtin_crs(eff_crs)
            )
        else:
            eff_source_crs = "EPSG:4326"
        if not eff_is_geo and eff_source_crs == "EPSG:4326":
            eff_source_crs = None

        eff_affine: list[float] | None = None
        if affine is not None:
            if len(affine) != 6:
                raise ValueError(
                    f"affine must have 6 elements [origin_x, px_x, rot_x, origin_y, rot_y, px_y], got {len(affine)}"
                )
            eff_affine = [float(v) for v in affine]
        elif detected_affine is not None:
            eff_affine = detected_affine

        # Infer extent & north-up orientation from explicit 1D lon/lat arrays if given.
        if lon is not None and lat is not None:
            raw_lon = np.asarray(lon, dtype=np.float64).ravel()
            lon_arr = _geo_io._unwrap_lon_centers(raw_lon) if eff_is_geo else raw_lon
            lat_arr = np.asarray(lat, dtype=np.float64).ravel()
            if lon_arr.size < 2 or lat_arr.size < 2:
                raise ValueError("lon and lat arrays must have at least 2 elements")
            if lon_arr[0] > lon_arr[-1]:
                arr = arr[:, ::-1, ...] if arr.ndim == 3 else arr[:, ::-1]
                lon_arr = lon_arr[::-1]
            if lat_arr[0] < lat_arr[-1]:
                arr = arr[::-1, :, ...] if arr.ndim == 3 else arr[::-1, :]
                lat_arr = lat_arr[::-1]
            lon_lo, lon_hi = _geo_io._centers_to_extent_1d(lon_arr)
            lat_lo, lat_hi = _geo_io._centers_to_extent_1d(lat_arr)
            detected_extent = (lon_lo, lon_hi, lat_lo, lat_hi)
            eff_affine = None
        elif lon is not None:
            raw_lon = np.asarray(lon, dtype=np.float64).ravel()
            lon_arr = _geo_io._unwrap_lon_centers(raw_lon) if eff_is_geo else raw_lon
            if lon_arr.size < 2:
                raise ValueError("lon array must have at least 2 elements")
            if lon_arr[0] > lon_arr[-1]:
                arr = arr[:, ::-1, ...] if arr.ndim == 3 else arr[:, ::-1]
                lon_arr = lon_arr[::-1]
            lon_lo, lon_hi = _geo_io._centers_to_extent_1d(lon_arr)
            lat_lo, lat_hi = (
                (detected_extent[2], detected_extent[3])
                if detected_extent is not None
                else (-90.0, 90.0)
            )
            detected_extent = (lon_lo, lon_hi, lat_lo, lat_hi)
            eff_affine = None
        elif lat is not None:
            lat_arr = np.asarray(lat, dtype=np.float64).ravel()
            if lat_arr.size < 2:
                raise ValueError("lat array must have at least 2 elements")
            if lat_arr[0] < lat_arr[-1]:
                arr = arr[::-1, :, ...] if arr.ndim == 3 else arr[::-1, :]
                lat_arr = lat_arr[::-1]
            lat_lo, lat_hi = _geo_io._centers_to_extent_1d(lat_arr)
            lon_lo, lon_hi = (
                (detected_extent[0], detected_extent[1])
                if detected_extent is not None
                else (-180.0, 180.0)
            )
            detected_extent = (lon_lo, lon_hi, lat_lo, lat_hi)
            eff_affine = None

        if extent is not None:
            if len(extent) != 4:
                raise ValueError(
                    f"extent must have 4 elements (lon_min, lon_max, lat_min, lat_max), got {len(extent)}"
                )
            lon_min, lon_max, lat_min, lat_max = (float(v) for v in extent)
            if affine is None:
                eff_affine = None
        elif detected_extent is not None:
            lon_min, lon_max, lat_min, lat_max = detected_extent
        else:
            lon_min, lon_max, lat_min, lat_max = (-180.0, 180.0, -90.0, 90.0)

        out_rows, out_cols = int(out_shape[0]), int(out_shape[1])
        if out_rows <= 0 or out_cols <= 0:
            raise ValueError(f"out_shape must be positive, got {out_shape}")

        # Exotic projected CRS (outside pure-Rust built-in set): use pyproj fallback or raise ValueError
        warped_rgba_already_masked = False
        if eff_crs is not None and not eff_is_geo and eff_source_crs is None:
            eff_nd_warp = nodata if nodata is not None else detected_nodata
            if arr.ndim == 3:
                warp_nd: Any = eff_nd_warp
            else:
                warp_nd = (
                    float(eff_nd_warp)
                    if eff_nd_warp is not None
                    and not isinstance(eff_nd_warp, (tuple, list, np.ndarray))
                    and np.isfinite(float(eff_nd_warp))
                    else None
                )
            arr, (lon_min, lon_max, lat_min, lat_max) = (
                _geo_io.warp_raster_to_wgs84_pyproj(
                    arr,
                    crs=eff_crs,
                    extent=(lon_min, lon_max, lat_min, lat_max),
                    affine=eff_affine,
                    interp=str(interp),
                    nodata=warp_nd,
                    out_shape=(out_rows, out_cols),
                    context="geo_raster",
                )
            )
            eff_source_crs = "EPSG:4326"
            eff_affine = None
            if arr.ndim == 3:
                warped_rgba_already_masked = True

        rust_source_crs = (
            eff_source_crs
            if eff_source_crs is not None and eff_source_crs != "EPSG:4326"
            else None
        )

        # 3D RGB / RGBA raster branch
        if arr.ndim == 3:
            if arr.shape[2] not in (3, 4):
                raise ValueError(
                    f"3D geo_raster expects 3 (RGB) or 4 (RGBA) channels, got shape {arr.shape}"
                )
            nrows_im, ncols_im, nch = arr.shape
            if warped_rgba_already_masked and arr.dtype == np.uint8 and nch == 4:
                rgba_u8 = np.ascontiguousarray(arr, dtype=np.uint8)
            else:
                raw_f = arr.astype(np.float64, copy=False)
                invalid_mask = np.any(~np.isfinite(raw_f), axis=2)

                rgb_nodata = nodata if nodata is not None else detected_nodata
                if rgb_nodata is not None:
                    if isinstance(rgb_nodata, (tuple, list, np.ndarray)):
                        nd_vec = np.asarray(rgb_nodata, dtype=np.float64).ravel()
                        if nd_vec.size not in (3, 4):
                            raise ValueError(
                                f"RGB/RGBA nodata sequence must have 3 or 4 values, got {nd_vec.size}"
                            )
                        ch_n = min(nch, nd_vec.size)
                        tol = 1e-6 * np.maximum(np.abs(nd_vec[:ch_n]), 1.0)
                        nd_match = np.all(
                            np.abs(raw_f[:, :, :ch_n] - nd_vec[:ch_n]) <= tol, axis=2
                        )
                        invalid_mask |= nd_match
                    else:
                        nd_scalar = float(rgb_nodata)
                        if np.isfinite(nd_scalar):
                            tol = 1e-6 * max(abs(nd_scalar), 1.0)
                            nd_match = np.all(
                                np.abs(raw_f[:, :, :3] - nd_scalar) <= tol, axis=2
                            )
                            invalid_mask |= nd_match

                if arr.dtype.kind == "f":
                    safe_f = np.where(np.isfinite(raw_f), raw_f, 0.0)
                    rgb_u8 = np.clip(np.round(safe_f * 255.0), 0.0, 255.0).astype(
                        np.uint8
                    )
                else:
                    rgb_u8 = np.clip(arr, 0, 255).astype(np.uint8)
                if nch == 3:
                    rgba_u8 = np.empty((nrows_im, ncols_im, 4), dtype=np.uint8)
                    rgba_u8[:, :, :3] = rgb_u8
                    rgba_u8[:, :, 3] = 255
                else:
                    rgba_u8 = np.array(rgb_u8, dtype=np.uint8, copy=True)
                if np.any(invalid_mask):
                    rgba_u8[invalid_mask] = 0
            self._handle.add_geo_rgba_raster(
                self._id,
                rgba_u8.tobytes(),
                nrows_im,
                ncols_im,
                lon_min=lon_min,
                lon_max=lon_max,
                lat_min=lat_min,
                lat_max=lat_max,
                interp=str(interp),
                out_rows=out_rows,
                out_cols=out_cols,
                alpha=float(alpha),
                label=label,
                zorder=int(zorder) if zorder is not None else None,
                source_crs=rust_source_crs,
                affine=eff_affine,
            )
            mappable = Mappable("Viridis", 0.0, 1.0, self._id)
            self._last_mappable = mappable
            return mappable

        eff_nodata = float(nodata) if nodata is not None else detected_nodata

        # 2D scalar raster branch
        arr_f64 = np.ascontiguousarray(arr, dtype=np.float64)
        arr_for_style = arr_f64
        if eff_nodata is not None and np.isfinite(eff_nodata):
            tol = 1e-12 * max(abs(eff_nodata), 1.0)
            arr_for_style = np.where(
                np.abs(arr_f64 - eff_nodata) <= tol, np.nan, arr_f64
            )

        mappable = self._resolve_2d_style(
            arr_for_style,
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
            values_centers=kwargs.pop("values", None),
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
        if auto_cbar_label is not None:
            mappable.cbar_label = auto_cbar_label

        lo, hi = self._handle.add_geo_raster(
            self._id,
            arr_f64,
            lon_min=lon_min,
            lon_max=lon_max,
            lat_min=lat_min,
            lat_max=lat_max,
            colormap=mappable.colormap,
            vmin=mappable.vmin,
            vmax=mappable.vmax,
            interp=str(interp),
            nodata=eff_nodata,
            out_rows=out_rows,
            out_cols=out_cols,
            alpha=float(alpha),
            label=label,
            zorder=int(zorder) if zorder is not None else None,
            source_crs=rust_source_crs,
            affine=eff_affine,
        )
        mappable.vmin = float(lo)
        mappable.vmax = float(hi)
        self._last_mappable = mappable
        self._maybe_add_guides(
            mappable,
            colorbar=colorbar,
            colorbar_kw=colorbar_kw,
        )
        return mappable

    def geo_vector(
        self,
        source: Any,
        *,
        crs: Any = None,
        facecolor: Any = None,
        edgecolor: Any = None,
        linewidth: float = 0.8,
        alpha: float | None = None,
        color: Any = None,
        size: float = 24.0,
        marker: str = "o",
        column: str | None = None,
        cmap: Any = "Viridis",
        vmin: float | None = None,
        vmax: float | None = None,
        missing_color: Any = None,
        colorbar: Any = False,
        colorbar_kw: dict[str, Any] | None = None,
        label: str | None = None,
        zorder: int | None = None,
        **kwargs: Any,
    ) -> Mappable | Axes:
        """Plot geographic vector overlays (GeoJSON, Shapefile, GeoParquet, or ``__geo_interface__``).

        Projects Polygons, MultiPolygons, LineStrings, MultiLineStrings, Points, and
        MultiPoints cleanly across all 51 built-in geographic projections with antimeridian
        seam handling and zero mandatory ``geopandas``/``shapely``/``fiona`` dependency.

        Parameters
        ----------
        source : Path, str, dict, or __geo_interface__ object
            Path to ``.geojson``/``.json``, ``.shp`` (ESRI Shapefile), or
            ``.parquet``/``.geoparquet`` (GeoParquet); a GeoJSON dict or string;
            or any object implementing ``__geo_interface__`` (e.g. ``GeoDataFrame``,
            ``shapely`` geometries).
        crs : str, Mapping, or CRS-like, optional
            Explicit source CRS overriding any CRS embedded in a Shapefile ``.prj``,
            GeoParquet metadata, or ``__geo_interface__`` object. Coordinates are
            reprojected exactly once from ``crs`` to WGS84 (built-in CRSs in pure Rust;
            exotic CRSs via ``pyproj`` when installed).
        facecolor, edgecolor : color-like, optional
            Fill and stroke colors for polygon geometries.
        linewidth : float, default 0.8
            Stroke width in points for polygon edges and polylines.
        alpha : float, optional
            Opacity in ``[0, 1]``.
        color : color-like, optional
            Convenience uniform color for lines/points (and polygon fill if ``facecolor``
            is omitted).
        size : float, default 24.0
            Marker area in points² for Point/MultiPoint geometries.
        marker : str, default "o"
            Marker shape for Point/MultiPoint geometries.
        column : str, optional
            Feature attribute column name for continuous choropleth coloring.
        cmap : str or Colormap, default "Viridis"
            Colormap used when ``column`` is specified.
        vmin, vmax : float, optional
            Explicit normalization bounds when ``column`` is specified.
        missing_color : color-like, optional
            Fallback color for features with missing / ``NaN`` attribute values.
        colorbar : bool or str, default False
            If truthy and ``column`` is specified, attach a colorbar.
        colorbar_kw : dict, optional
            Extra keyword arguments forwarded to ``ax.colorbar(...)``.
        label : str, optional
            Optional legend label.
        zorder : int, optional
            Drawing layer order.

        Returns
        -------
        Mappable or Axes
            Returns a ``Mappable`` when ``column`` is provided, otherwise ``self``.

        Example
        -------
        >>> fig, ax = plt.subplots(proj="robinson")
        >>> m = ax.geo_vector("regions.geojson", column="score", cmap="Plasma", colorbar=True)
        """
        import json as _json

        from . import geo_io as _geo_io

        fc = _geo_io.load_geo_vector(source, crs=crs)
        raw_features = fc.get("features", [])

        def _coerce_hex(col_val: Any) -> str | None:
            if col_val is None:
                return None
            if isinstance(col_val, str):
                low = col_val.strip().lower()
                if low in ("none", "transparent", ""):
                    return "none"
                return col_val
            return rgba_to_hex(parse_color_rgba(col_val), include_alpha=True)

        def _extract_val(props: Mapping[str, Any], col_name: str) -> float:
            raw_v = props.get(col_name)
            if raw_v is None or isinstance(raw_v, bool):
                return float("nan")
            try:
                v = float(raw_v)
                return v if np.isfinite(v) else float("nan")
            except (TypeError, ValueError):
                return float("nan")

        def _iter_atomic_geoms(geom: Any) -> list[dict[str, Any]]:
            if not isinstance(geom, Mapping):
                return []
            gt = geom.get("type")
            if gt == "GeometryCollection":
                out_g: list[dict[str, Any]] = []
                for sub in geom.get("geometries", []):
                    out_g.extend(_iter_atomic_geoms(sub))
                return out_g
            return [dict(geom)]

        poly_features: list[dict[str, Any]] = []
        line_entries: list[tuple[list[list[float]], float]] = []
        point_xs: list[float] = []
        point_ys: list[float] = []
        point_vals: list[float] = []
        all_col_vals: list[float] = []

        for feat in raw_features:
            props = feat.get("properties") or {}
            geom = feat.get("geometry")
            if geom is None:
                continue
            val = _extract_val(props, column) if column is not None else float("nan")
            if column is not None and np.isfinite(val):
                all_col_vals.append(val)

            for ag in _iter_atomic_geoms(geom):
                gt = ag.get("type")
                coords = ag.get("coordinates")
                if not coords:
                    continue
                if gt in ("Polygon", "MultiPolygon"):
                    poly_features.append(
                        {
                            "type": "Feature",
                            "geometry": ag,
                            "properties": {
                                "__plotato_val__": (val if np.isfinite(val) else None)
                            },
                        }
                    )
                elif gt == "LineString":
                    line_entries.append((coords, val))
                elif gt == "MultiLineString":
                    for sub_line in coords:
                        if sub_line:
                            line_entries.append((sub_line, val))
                elif gt == "Point":
                    if len(coords) >= 2:
                        point_xs.append(float(coords[0]))
                        point_ys.append(float(coords[1]))
                        point_vals.append(val)
                elif gt == "MultiPoint":
                    for pt in coords:
                        if len(pt) >= 2:
                            point_xs.append(float(pt[0]))
                            point_ys.append(float(pt[1]))
                            point_vals.append(val)

        eff_edge = _coerce_hex(edgecolor)
        eff_missing = _coerce_hex(missing_color)
        eff_zorder = int(zorder) if zorder is not None else None

        if column is not None:
            val_arr = np.asarray(all_col_vals, dtype=np.float64)
            mappable = self._resolve_2d_style(
                val_arr if val_arr.size > 0 else np.asarray([0.0, 1.0]),
                cmap=cmap,
                colormap=kwargs.pop("colormap", None),
                vmin=vmin,
                vmax=vmax,
                norm=kwargs.pop("norm", None),
                default_discrete=False,
            )
            mappable.cbar_label = str(column)
            lo, hi = float(mappable.vmin), float(mappable.vmax)
            cm_obj = cmap if isinstance(cmap, Colormap) else Colormap(cmap)
            span = (hi - lo) if abs(hi - lo) > 1e-15 else 1.0
            miss_hex = (
                eff_missing
                if (eff_missing is not None and eff_missing != "none")
                else "#d1d5db"
            )

            if poly_features:
                poly_fc = {
                    "type": "FeatureCollection",
                    "features": poly_features,
                }
                self._handle.add_geojson_choropleth(
                    self._id,
                    _json.dumps(poly_fc),
                    "__plotato_val__",
                    colormap=mappable.colormap,
                    vmin=lo,
                    vmax=hi,
                    edgecolor=None if eff_edge == "none" else eff_edge,
                    edgewidth=0.0 if eff_edge == "none" else float(linewidth),
                    alpha=float(alpha) if alpha is not None else 0.9,
                    missing_color=miss_hex,
                    zorder=eff_zorder,
                )

            if line_entries:
                line_alpha = float(alpha) if alpha is not None else 0.9
                for idx_l, (coords_l, v_l) in enumerate(line_entries):
                    xs = [float(p[0]) for p in coords_l if len(p) >= 2]
                    ys = [float(p[1]) for p in coords_l if len(p) >= 2]
                    if len(xs) < 2:
                        continue
                    if np.isfinite(v_l):
                        t = float(np.clip((v_l - lo) / span, 0.0, 1.0))
                        c_hex = rgba_to_hex(cm_obj.sample_rgba(t), include_alpha=False)
                    else:
                        c_hex = miss_hex
                    self.plot(
                        xs,
                        ys,
                        color=c_hex,
                        linewidth=float(linewidth),
                        alpha=line_alpha,
                        label=label if (idx_l == 0 and not poly_features) else None,
                        zorder=eff_zorder,
                    )

            if point_xs:
                pt_alpha = float(alpha) if alpha is not None else 0.95
                self.scatter(
                    point_xs,
                    point_ys,
                    c=point_vals,
                    cmap=cmap,
                    vmin=lo,
                    vmax=hi,
                    s=float(size),
                    marker=marker,
                    edgecolor=None if eff_edge == "none" else eff_edge,
                    alpha=pt_alpha,
                    label=label if (not poly_features and not line_entries) else None,
                    zorder=eff_zorder,
                )

            self._last_mappable = mappable
            self._maybe_add_guides(
                mappable,
                colorbar=colorbar,
                colorbar_kw=colorbar_kw,
            )
            return mappable

        # Uniform styling mode (column is None)
        if poly_features:
            eff_face = _coerce_hex(facecolor if facecolor is not None else color)
            if eff_face is None:
                eff_face = "#4c78a8"
            poly_alpha = float(alpha) if alpha is not None else 0.65
            if eff_face == "none":
                fill_col = "#000000"
                fill_alpha = 0.0
            else:
                fill_col = eff_face
                fill_alpha = poly_alpha
            poly_edge = eff_edge if eff_edge is not None else "#1f2937"
            poly_fc = {
                "type": "FeatureCollection",
                "features": poly_features,
            }
            self._handle.add_geojson_choropleth(
                self._id,
                _json.dumps(poly_fc),
                "__plotato_missing_prop__",
                colormap="Viridis",
                edgecolor=None if poly_edge == "none" else poly_edge,
                edgewidth=0.0 if poly_edge == "none" else float(linewidth),
                alpha=fill_alpha,
                missing_color=fill_col,
                missing_alpha=fill_alpha,
                zorder=eff_zorder,
            )

        if line_entries:
            eff_line = _coerce_hex(
                color
                if color is not None
                else (edgecolor if edgecolor is not None else "#1f2937")
            )
            if eff_line is None or eff_line == "none":
                eff_line = "#1f2937"
            line_alpha = float(alpha) if alpha is not None else 0.9
            # Batch polylines with NaN separators into a single line series for speed
            bx: list[float] = []
            by: list[float] = []
            for coords_l, _ in line_entries:
                pts = [(float(p[0]), float(p[1])) for p in coords_l if len(p) >= 2]
                if len(pts) < 2:
                    continue
                if bx:
                    bx.append(float("nan"))
                    by.append(float("nan"))
                for px, py in pts:
                    bx.append(px)
                    by.append(py)
            if bx:
                self.plot(
                    bx,
                    by,
                    color=eff_line,
                    linewidth=float(linewidth),
                    alpha=line_alpha,
                    label=label if not poly_features else None,
                    zorder=eff_zorder,
                )

        if point_xs:
            eff_pt = _coerce_hex(
                color
                if color is not None
                else (facecolor if facecolor is not None else "#e45756")
            )
            if eff_pt is None or eff_pt == "none":
                eff_pt = "#e45756"
            pt_alpha = float(alpha) if alpha is not None else 0.92
            self.scatter(
                point_xs,
                point_ys,
                color=eff_pt,
                s=float(size),
                marker=marker,
                edgecolor=None if eff_edge == "none" else eff_edge,
                alpha=pt_alpha,
                label=label if (not poly_features and not line_entries) else None,
                zorder=eff_zorder,
            )

        return self

    def basemap(self, preset: BasemapName | str = "physical") -> Axes:
        """Apply a curated cartographic basemap theme to a geographic axes.

        Coordinates land, ocean, coastlines, borders, lakes, rivers, graticules,
        canvas facecolor, and frame contrast in a single call.

        Parameters
        ----------
        preset : {"physical", "dark", "minimal", "voyager", "ocean", "blueprint"} or str, default "physical"
            Named basemap preset (also accepts common aliases).

        Returns
        -------
        Axes
            This axes for method chaining.

        Example
        -------
        >>> fig, ax = plt.subplots(proj="eqearth")
        >>> ax.basemap("dark")
        """
        self._handle.set_basemap(self._id, str(preset))
        return self

    def great_circle(
        self,
        lon0: float,
        lat0: float,
        lon1: float,
        lat1: float,
        *,
        color: Any = None,
        lw: float = 1.8,
        linewidth: float | None = None,
        ls: str = "-",
        linestyle: str | None = None,
        alpha: float = 0.9,
        n_points: int = 96,
        n_arrows: int = 1,
        arrow_size: float = 6.5,
        endpoint_markers: bool = True,
        marker_size: float = 28.0,
        label: str | None = None,
        zorder: int | None = None,
    ) -> float:
        """Draw a geodesic great-circle route with antimeridian splitting and directional arrows.

        Parameters
        ----------
        lon0, lat0 : float
            Origin longitude and latitude in degrees.
        lon1, lat1 : float
            Destination longitude and latitude in degrees.
        color : str or RGB(A), optional
            Route line and marker color (defaults to the next axes cycle color).
        lw, linewidth : float, default 1.8
            Route stroke width in points (``linewidth`` overrides ``lw``).
        ls, linestyle : str, default "-"
            Line style (``"-"``, ``"--"``, ``":"``, ``"-."``).
        alpha : float, default 0.9
            Stroke opacity in ``[0, 1]``.
        n_points : int, default 96
            Number of spherical interpolation samples along the geodesic.
        n_arrows : int, default 1
            Number of evenly spaced directional arrowheads along the route.
        arrow_size : float, default 6.5
            Arrowhead size in points.
        endpoint_markers : bool, default True
            Draw circular markers at the origin and destination.
        marker_size : float, default 28.0
            Endpoint marker area in ``pt**2``.
        label : str, optional
            Legend label for the route.
        zorder : int, optional
            Layering priority.

        Returns
        -------
        float
            Great-circle distance between origin and destination in kilometers.

        Example
        -------
        >>> fig, ax = plt.subplots(proj="eqearth")
        >>> dist_km = ax.great_circle(139.69, 35.69, -122.42, 37.77, color="#38bdf8")
        """
        eff_lw = float(linewidth if linewidth is not None else lw)
        eff_ls = str(linestyle if linestyle is not None else ls)
        eff_color = _coerce_single_color(color)
        return float(
            self._handle.add_great_circle(
                self._id,
                float(lon0),
                float(lat0),
                float(lon1),
                float(lat1),
                color=str(eff_color) if eff_color is not None else None,
                linewidth=eff_lw,
                linestyle=eff_ls,
                alpha=float(alpha),
                n_points=int(n_points),
                n_arrows=int(n_arrows),
                arrow_size=float(arrow_size),
                endpoint_markers=bool(endpoint_markers),
                marker_size=float(marker_size),
                label=str(label) if label is not None else None,
                zorder=int(zorder) if zorder is not None else None,
            )
        )

    def tissot(
        self,
        lons: Any,
        lats: Any,
        *,
        radius_km: float = 500.0,
        color: Any = None,
        edgecolor: Any = None,
        edgewidth: float = 0.8,
        alpha: float = 0.35,
        n_points: int = 64,
        zorder: int | None = None,
    ) -> int:
        """Draw Tissot's indicatrix geodesic circles to visualize projection distortion.

        Parameters
        ----------
        lons, lats : array-like of float
            Paired center longitudes and latitudes in degrees (1D sequences or matching
            2D meshgrid arrays).
        radius_km : float, default 500.0
            True geodesic radius of each spherical circle in kilometers.
        color : str or RGB(A), optional
            Fill color for the indicatrices (defaults to the next axes cycle color).
        edgecolor : str or RGB(A), optional
            Outline stroke color (defaults to ``color``).
        edgewidth : float, default 0.8
            Outline stroke width in points.
        alpha : float, default 0.35
            Fill opacity in ``[0, 1]``.
        n_points : int, default 64
            Number of vertices sampled per circle.
        zorder : int, optional
            Layering priority.

        Returns
        -------
        int
            Number of projected polygon patches emitted.

        Example
        -------
        >>> import numpy as np
        >>> lon, lat = np.meshgrid(np.arange(-150, 180, 60), np.arange(-60, 90, 30))
        >>> n_patches = ax.tissot(lon, lat, radius_km=450.0)
        """
        lon_list = [
            float(v) for v in np.atleast_1d(np.asarray(lons, dtype=np.float64)).ravel()
        ]
        lat_list = [
            float(v) for v in np.atleast_1d(np.asarray(lats, dtype=np.float64)).ravel()
        ]
        eff_color = _coerce_single_color(color)
        eff_edgecolor = _coerce_single_color(edgecolor)
        return int(
            self._handle.add_tissot(
                self._id,
                lon_list,
                lat_list,
                float(radius_km),
                color=str(eff_color) if eff_color is not None else None,
                edgecolor=str(eff_edgecolor) if eff_edgecolor is not None else None,
                edgewidth=float(edgewidth),
                alpha=float(alpha),
                n_points=int(n_points),
                zorder=int(zorder) if zorder is not None else None,
            )
        )

    def north_arrow(
        self,
        *,
        x: float = 0.92,
        y: float = 0.86,
        size: float = 0.10,
        label: str = "N",
        color: Any = None,
        accent_color: Any = None,
    ) -> Axes:
        """Add a two-tone cartographic compass north arrow in axes-fraction coordinates.

        Parameters
        ----------
        x, y : float, default 0.92, 0.86
            Center position in axes-fraction coordinates ``[0, 1]``.
        size : float, default 0.10
            Arrow height as a fraction of the axes height.
        label : str, default "N"
            Label placed above the compass tip (pass ``""`` to hide).
        color : str or RGB(A), optional
            Primary dark/foreground facet color (auto-contrasted if omitted).
        accent_color : str or RGB(A), optional
            Secondary light/accent facet color (auto-contrasted if omitted).

        Returns
        -------
        Axes
            This axes for method chaining.

        Example
        -------
        >>> fig, ax = plt.subplots(proj="robin")
        >>> ax.basemap("physical").north_arrow()
        """
        eff_color = _coerce_single_color(color)
        eff_accent = _coerce_single_color(accent_color)
        self._handle.add_north_arrow(
            self._id,
            x_frac=float(x),
            y_frac=float(y),
            size_frac=float(size),
            label=str(label),
            color=str(eff_color) if eff_color is not None else None,
            accent_color=str(eff_accent) if eff_accent is not None else None,
        )
        return self

    def geo_scalebar(
        self,
        *,
        x: float = 0.08,
        y: float = 0.08,
        length: float | None = None,
        units: ScalebarUnits | str = "km",
        color: Any = None,
        bg_color: Any = None,
        segments: int = 4,
    ) -> float:
        """Add an alternating-segment geodesic scale bar calibrated at the map center.

        Parameters
        ----------
        x, y : float, default 0.08, 0.08
            Lower-left anchor in axes-fraction coordinates ``[0, 1]``.
        length : float, optional
            Explicit scale bar length in ``units``; when omitted, a clean rounded
            length is chosen automatically from the map's geodesic span.
        units : {"km", "mi"} or str, default "km"
            Distance units for the scale bar ticks and label.
        color : str or RGB(A), optional
            Primary bar and tick color (auto-contrasted if omitted).
        bg_color : str or RGB(A), optional
            Alternating segment fill color (auto-contrasted if omitted).
        segments : int, default 4
            Number of alternating light/dark segments.

        Returns
        -------
        float
            Rendered geodesic length of the scale bar in ``units``.

        Example
        -------
        >>> fig, ax = plt.subplots(proj="robin")
        >>> km = ax.geo_scalebar(units="km")
        """
        eff_color = _coerce_single_color(color)
        eff_bg = _coerce_single_color(bg_color)
        return float(
            self._handle.add_geo_scalebar(
                self._id,
                x_frac=float(x),
                y_frac=float(y),
                length=float(length) if length is not None else None,
                units=str(units),
                color=str(eff_color) if eff_color is not None else None,
                bg_color=str(eff_bg) if eff_bg is not None else None,
                segments=int(segments),
            )
        )

    def hawkeye(self, extent: Any, **kwargs: Any) -> Axes:
        """Add an inset geographic overview map highlighting `extent`."""
        from . import extra_plots as _extra_plots

        return _extra_plots.hawkeye(self, extent, **kwargs)

    def curvedtext(self, x: Any, y: Any, text: str, **kwargs: Any) -> Axes:
        """Place text characters along a polyline curve `(x, y)`."""
        from . import extra_plots as _extra_plots

        return _extra_plots.curvedtext(self, x, y, text, **kwargs)

    def auto_align_text(self, texts_or_points: Any = None, **kwargs: Any) -> Axes:
        """Iteratively repel overlapping text labels and optionally draw leader arrows."""
        from . import extra_plots as _extra_plots

        return _extra_plots.align_text(self, texts_or_points, **kwargs)

    def stairs(self, values: Any, edges: Any = None, **kwargs: Any) -> Axes:
        """Draw a stepwise-constant stair plot."""
        from . import extra_plots as _extra_plots

        return _extra_plots.stairs(self, values, edges, **kwargs)

    def ecdf(self, data: Any, **kwargs: Any) -> Axes:
        """Draw an empirical cumulative distribution function."""
        from . import extra_plots as _extra_plots

        return _extra_plots.ecdf(self, data, **kwargs)

    def triplot(self, *args: Any, data: Any = None, **kwargs: Any) -> Axes:
        """Draw an unstructured triangular mesh wireframe (`triplot(x, y, [triangles], [fmt])` or `triplot(triangulation, [fmt])`)."""
        from . import extra_plots as _extra_plots

        eff_args = list(args)
        if data is not None:
            eff_args = [
                data[a] if (isinstance(a, str) and a in data) else a for a in eff_args
            ]

        x: Any = None
        y: Any = None
        triangles: Any = kwargs.pop("triangles", None)
        fmt: str | None = None

        if (
            len(eff_args) >= 1
            and hasattr(eff_args[0], "x")
            and hasattr(eff_args[0], "y")
            and hasattr(eff_args[0], "triangles")
        ):
            tri_obj = eff_args[0]
            x, y, triangles = tri_obj.x, tri_obj.y, tri_obj.triangles
            if len(eff_args) >= 2 and isinstance(eff_args[1], str):
                fmt = eff_args[1]
        elif len(eff_args) == 2:
            x, y = eff_args[0], eff_args[1]
        elif len(eff_args) == 3:
            x, y = eff_args[0], eff_args[1]
            if isinstance(eff_args[2], str):
                fmt = eff_args[2]
            else:
                triangles = eff_args[2]
        elif len(eff_args) >= 4:
            x, y, triangles = eff_args[0], eff_args[1], eff_args[2]
            if isinstance(eff_args[3], str):
                fmt = eff_args[3]
        else:
            raise TypeError(
                f"triplot() expected (x, y, ...) or (triangulation, ...), got {len(eff_args)} args"
            )

        if fmt is not None:
            f_col, f_mk, f_ls = _parse_mpl_fmt(fmt)
            if f_col is not None and "color" not in kwargs and "c" not in kwargs:
                kwargs["color"] = f_col
            if f_mk is not None and "marker" not in kwargs:
                kwargs["marker"] = f_mk
            if f_ls is not None and "linestyle" not in kwargs and "ls" not in kwargs:
                kwargs["linestyle"] = f_ls

        return _extra_plots.triplot(self, x, y, triangles, **kwargs)

    def bar_label(self, xs: Any, heights: Any, **kwargs: Any) -> Axes:
        """Annotate bar heights/values above or beside bars."""
        from . import extra_plots as _extra_plots

        return _extra_plots.bar_label(self, xs, heights, **kwargs)

    def clabel(self, cs: Any = None, **kwargs: Any) -> Axes:
        """Place inline contour labels along contour isolines (Cartesian or triangular)."""
        from . import extra_plots as _extra_plots

        target = (
            cs
            if cs is not None
            else (
                self._last_contour_data
                if self._last_contour_data is not None
                else self._last_tricontour_data
            )
        )
        kw = dict(kwargs)
        kw.pop("weight", None)
        kw.pop("fontweight", None)
        if "size" in kw and "fontsize" not in kw:
            kw["fontsize"] = kw.pop("size")
        else:
            kw.pop("size", None)
        if "fontsize" in kw and isinstance(kw["fontsize"], str):
            kw["fontsize"] = _coerce_fontsize_pt(kw["fontsize"])
        return _extra_plots.clabel(self, target, **kw)

    def quiverkey(self, *args: Any, **kwargs: Any) -> Axes:
        """Draw a reference quiver arrow and label key on the axes."""
        from . import extra_plots as _extra_plots

        if len(args) == 5:
            _, x_pos, y_pos, u_val, label = args
            return _extra_plots.quiverkey(self, x_pos, y_pos, u_val, label, **kwargs)
        return _extra_plots.quiverkey(self, *args, **kwargs)

    def broken_barh(self, xranges: Any, yrange: Any, **kwargs: Any) -> Axes:
        """Draw a horizontal sequence of disjoint rectangular bars."""
        from . import extra_plots as _extra_plots

        return _extra_plots.broken_barh(self, xranges, yrange, **kwargs)

    def eventplot(self, positions: Any, **kwargs: Any) -> Axes:
        """Draw identical parallel tick lines at the given event positions."""
        from . import extra_plots as _extra_plots

        return _extra_plots.eventplot(self, positions, **kwargs)

    def axline(self, xy1: Any, xy2: Any = None, **kwargs: Any) -> Axes:
        """Draw an infinitely extended straight line through `xy1` and `xy2` or with `slope`."""
        from . import extra_plots as _extra_plots

        return _extra_plots.axline(self, xy1, xy2=xy2, **kwargs)

    def arrow(self, x: float, y: float, dx: float, dy: float, **kwargs: Any) -> Axes:
        """Draw an arrow from `(x, y)` to `(x + dx, y + dy)`."""
        from . import extra_plots as _extra_plots

        return _extra_plots.arrow(self, x, y, dx, dy, **kwargs)

    def fill(self, *args: Any, **kwargs: Any) -> Axes:
        """Plot filled polygons from `(x, y, ...)` (or `(t, l, r, ...)` on ternary axes) coordinate sequences."""
        from . import extra_plots as _extra_plots

        if self._is_ternary and len(args) >= 3 and not isinstance(args[2], str):
            tx, ty = self._project_ternary(args[0], args[1], args[2])
            args = (tx, ty, *args[3:])
        return _extra_plots.fill(self, *args, **kwargs)

    def table(self, cellText: Any = None, **kwargs: Any) -> Axes:
        """Render a tabular summary grid attached to the axes."""
        from . import extra_plots as _extra_plots

        return _extra_plots.table(self, cellText=cellText, **kwargs)

    def specgram(self, x: Any, **kwargs: Any) -> Mappable:
        """Plot a spectrogram of a 1D signal."""
        from . import extra_plots as _extra_plots

        return _extra_plots.specgram(self, x, **kwargs)

    def psd(self, x: Any, **kwargs: Any) -> Any:
        """Plot the power spectral density of a 1D signal."""
        from . import extra_plots as _extra_plots

        return _extra_plots.psd(self, x, **kwargs)

    def csd(self, x: Any, y: Any, **kwargs: Any) -> Any:
        """Plot the cross spectral density of two 1D signals."""
        from . import extra_plots as _extra_plots

        return _extra_plots.csd(self, x, y, **kwargs)

    def cohere(self, x: Any, y: Any, **kwargs: Any) -> Any:
        """Plot the coherence between two 1D signals."""
        from . import extra_plots as _extra_plots

        return _extra_plots.cohere(self, x, y, **kwargs)

    def acorr(self, x: Any, **kwargs: Any) -> Any:
        """Plot the autocorrelation of a 1D signal."""
        from . import extra_plots as _extra_plots

        return _extra_plots.acorr(self, x, **kwargs)

    def xcorr(self, x: Any, y: Any, **kwargs: Any) -> Any:
        """Plot the cross-correlation between two 1D signals."""
        from . import extra_plots as _extra_plots

        return _extra_plots.xcorr(self, x, y, **kwargs)

    def magnitude_spectrum(self, x: Any, **kwargs: Any) -> Any:
        """Plot the magnitude spectrum of a 1D signal."""
        from . import extra_plots as _extra_plots

        return _extra_plots.magnitude_spectrum(self, x, **kwargs)

    def phase_spectrum(self, x: Any, **kwargs: Any) -> Any:
        """Plot the unwrapped phase spectrum of a 1D signal."""
        from . import extra_plots as _extra_plots

        return _extra_plots.phase_spectrum(self, x, **kwargs)

    def angle_spectrum(self, x: Any, **kwargs: Any) -> Any:
        """Plot the wrapped angle spectrum of a 1D signal."""
        from . import extra_plots as _extra_plots

        return _extra_plots.angle_spectrum(self, x, **kwargs)

    # ------------------------------------------------------------------
    # Axes Helpers
    # ------------------------------------------------------------------

    def indicate_inset_zoom(self, inset_ax: Any = None, **kwargs: Any) -> Axes:
        """Return `self` (zoom indicators are rendered natively by `inset(..., zoom=True)`)."""
        return self

    def set_prop_cycle(self, cycle: Any, **kwargs: Any) -> Axes:
        """Set the axes color cycle from a cycle name, `Cycle`, or color sequence."""
        if cycle is None and "color" in kwargs:
            cycle = kwargs["color"]
        if cycle is None:
            return self
        return self.format(cycle=resolve_cycle_spec(cycle))

    def get_center_of_axes(self) -> tuple[float, float]:
        """Return the normalized center `(0.5, 0.5)` of the axes."""
        return (0.5, 0.5)

    def correlation_to_angle(self, corr: Any) -> float | np.ndarray:
        """Convert correlation coefficient(s) in `[-1, 1]` to angle(s) in radians."""
        arr = np.asarray(corr, dtype=np.float64)
        ang = np.arccos(np.clip(arr, -1.0, 1.0))
        if np.isscalar(corr):
            return float(ang.item())
        return ang

    def plot_corr(self, correlation: Any, stddev: Any, **kwargs: Any) -> Axes:
        """Plot `(correlation, stddev)` curve/markers on a Taylor diagram axes."""
        return _plot_types.plot_corr(self, correlation, stddev, **kwargs)

    def scatter_corr(
        self, correlation: Any, stddev: Any, **kwargs: Any
    ) -> Mappable | Axes:
        """Scatter `(correlation, stddev)` markers on a Taylor diagram axes."""
        return _plot_types.scatter_corr(self, correlation, stddev, **kwargs)

    def barbs(
        self,
        *args: Any,
        color: str | None = None,
        c: str | None = None,
        length: float = 14.0,
        length_pt: float | None = None,
        linewidth: float | None = None,
        lw: float | None = None,
        alpha: float = 1.0,
        label: str | None = None,
        zorder: int | None = None,
    ) -> Axes:
        """Plot a 2D field of wind barbs (`barbs(U, V)` or `barbs(X, Y, U, V)`)."""
        if len(args) == 2:
            u = np.asarray(args[0], dtype=np.float64)
            v = np.asarray(args[1], dtype=np.float64)
            if u.ndim == 2:
                nrows, ncols = u.shape
                x, y = np.meshgrid(
                    np.arange(ncols, dtype=np.float64),
                    np.arange(nrows, dtype=np.float64),
                )
            else:
                x = np.arange(u.size, dtype=np.float64)
                y = np.zeros_like(x)
        elif len(args) == 4:
            x, y, u, v = args
        else:
            raise TypeError("barbs() expects (U, V) or (X, Y, U, V)")

        resolved_len = float(length_pt) if length_pt is not None else float(length)
        self._handle.add_barbs(
            self._id,
            x,
            y,
            u,
            v,
            color=color if color is not None else c,
            length_pt=resolved_len,
            linewidth=linewidth if linewidth is not None else lw,
            alpha=float(alpha),
            label=label,
            zorder=zorder,
        )
        return self

    def _parse_tri_args(
        self,
        args: tuple[Any, ...],
        *,
        z: Any = None,
        triangles: Any = None,
        data: Any = None,
        facecolors: Any = None,
        allow_levels_pos: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, Any, Any]:
        """Parse Matplotlib/UltraPlot triangular plot positional arguments."""
        eff = list(args)
        if data is not None:
            eff = [data[a] if (isinstance(a, str) and a in data) else a for a in eff]
        if z is not None and isinstance(z, str) and data is not None and z in data:
            z = data[z]

        pos_levels: Any = None
        if (
            len(eff) >= 1
            and hasattr(eff[0], "x")
            and hasattr(eff[0], "y")
            and hasattr(eff[0], "triangles")
        ):
            tri_obj = eff[0]
            x_val, y_val = tri_obj.x, tri_obj.y
            triangles = tri_obj.triangles if triangles is None else triangles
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
            x_val = x_val.values
        if _is_duck_xarray_dataarray(y_val):
            y_val = y_val.values
        if _is_duck_xarray_dataarray(z_val):
            z_val = z_val.values
        return (
            np.asarray(x_val, dtype=np.float64),
            np.asarray(y_val, dtype=np.float64),
            np.asarray(z_val, dtype=np.float64),
            triangles,
            pos_levels,
        )

    def tripcolor(
        self,
        *args: Any,
        z: Any = None,
        triangles: Any = None,
        data: Any = None,
        facecolors: Any = None,
        cmap: Any = None,
        colormap: Any = None,
        colors: Any = None,
        cmap_kw: dict[str, Any] | None = None,
        sequential: bool = False,
        cyclic: bool = False,
        diverging: bool | None = None,
        qualitative: bool = False,
        vmin: float | None = None,
        vmax: float | None = None,
        vcenter: float | None = None,
        norm: Any = None,
        norm_kw: dict[str, Any] | None = None,
        levels: Any = None,
        values: Any = None,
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
        transform: Any = None,
        alpha: float = 1.0,
        label: str | None = None,
        labels: Any = None,
        zorder: int | None = None,
        colorbar: Any = None,
        colorbar_kw: dict[str, Any] | None = None,
        legend: Any = None,
        legend_kw: dict[str, Any] | None = None,
        **extra_kwargs: Any,
    ) -> Mappable:
        """Plot a pseudocolor plot of an unstructured triangular grid `(x, y, z, triangles=None)` or `(triangulation, z)`."""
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
            zorder=zorder,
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
        *args: Any,
        z: Any = None,
        levels: Any = None,
        triangles: Any = None,
        data: Any = None,
        cmap: Any = None,
        colormap: Any = None,
        cmap_kw: dict[str, Any] | None = None,
        color: str | None = None,
        colors: Any = None,
        sequential: bool = False,
        cyclic: bool = False,
        diverging: bool | None = None,
        qualitative: bool = False,
        linestyles: Any = None,
        vmin: float | None = None,
        vmax: float | None = None,
        vcenter: float | None = None,
        norm: Any = None,
        norm_kw: dict[str, Any] | None = None,
        values: Any = None,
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
        transform: Any = None,
        alpha: float = 1.0,
        label: str | None = None,
        zorder: int | None = None,
        colorbar: Any = None,
        colorbar_kw: dict[str, Any] | None = None,
        legend: Any = None,
        legend_kw: dict[str, Any] | None = None,
        **extra_kwargs: Any,
    ) -> Mappable:
        """Draw contour lines on an unstructured triangular grid."""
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
            zorder=zorder,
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

    def tricontourf(
        self,
        *args: Any,
        z: Any = None,
        levels: Any = None,
        triangles: Any = None,
        data: Any = None,
        cmap: Any = None,
        colormap: Any = None,
        colors: Any = None,
        cmap_kw: dict[str, Any] | None = None,
        sequential: bool = False,
        cyclic: bool = False,
        diverging: bool | None = None,
        qualitative: bool = False,
        vmin: float | None = None,
        vmax: float | None = None,
        vcenter: float | None = None,
        norm: Any = None,
        norm_kw: dict[str, Any] | None = None,
        values: Any = None,
        discrete: bool | None = None,
        robust: bool | float | tuple[float, float] | None = None,
        symmetric: bool = False,
        positive: bool = False,
        negative: bool = False,
        nozero: bool = False,
        extend: str | None = None,
        labels: bool = False,
        labels_kw: dict[str, Any] | None = None,
        inbounds: bool | None = None,
        autoformat: bool = True,
        transform: Any = None,
        alpha: float = 1.0,
        label: str | None = None,
        zorder: int | None = None,
        colorbar: Any = None,
        colorbar_kw: dict[str, Any] | None = None,
        legend: Any = None,
        legend_kw: dict[str, Any] | None = None,
        **extra_kwargs: Any,
    ) -> Mappable:
        """Draw filled contours on an unstructured triangular grid."""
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
            zorder=zorder,
        )
        self._maybe_add_guides(
            mappable,
            colorbar=colorbar,
            colorbar_kw=colorbar_kw,
            legend=legend,
            legend_kw=legend_kw,
        )
        return mappable

    def cla(self) -> Axes:
        """Clear all series, patches, annotations, insets, panels, twins, and axes-level guides from this axes."""
        # Use Rust's authoritative descendant set so stale Python wrapper lists can never
        # touch a reused ID belonging to an unrelated sibling panel.
        removed_ids: set[int] = {int(self._id)}
        removed_ids.update(int(i) for i in self._handle.descendant_ids(self._id))

        self._datashade_layers.clear()
        fig = getattr(self, "_figure", None)
        if fig is not None:
            if hasattr(fig, "_datashade_axes"):
                for aid in removed_ids:
                    sub_ds = fig._datashade_axes.pop(aid, None)
                    if sub_ds is not None and hasattr(sub_ds, "_datashade_layers"):
                        sub_ds._datashade_layers.clear()
            if hasattr(fig, "_live_axes_wrappers"):
                for w_ax in list(fig._live_axes_wrappers):
                    w_id = int(getattr(w_ax, "_id", -1))
                    if w_id in removed_ids:
                        if hasattr(w_ax, "_datashade_layers"):
                            w_ax._datashade_layers.clear()
                        if hasattr(w_ax, "_custom_arrows"):
                            w_ax._custom_arrows.clear()
                        if hasattr(w_ax, "_fancy_arrows"):
                            w_ax._fancy_arrows.clear()
                        if w_id != int(self._id):
                            fig._live_axes_wrappers.discard(w_ax)
            if hasattr(fig, "_external_slots"):
                for rid in removed_ids:
                    fig._external_slots.pop(rid, None)
            if hasattr(fig, "_pending_1d_colorbars"):
                for k in [
                    k
                    for k in fig._pending_1d_colorbars
                    if k[0][0] == "axes" and k[0][1] in removed_ids
                ]:
                    slot = fig._pending_1d_colorbars.pop(k, None)
                    if slot is not None:
                        for p in slot.get("proxies", ()):
                            p._bind_id(None)
            if hasattr(fig, "_guide_queue"):
                for k in [
                    k
                    for k in fig._guide_queue
                    if k[1][0] == "axes" and k[1][1] in removed_ids
                ]:
                    slot = fig._guide_queue.pop(k, None)
                    if slot is not None:
                        for p in slot.get("proxies", ()):
                            p._bind_id(None)
                for qkey in list(fig._guide_queue.keys()):
                    slot = fig._guide_queue.get(qkey)
                    if not isinstance(slot, dict) or "auto_axes_ids" not in slot:
                        continue
                    old_ids = slot["auto_axes_ids"]
                    if not old_ids:
                        continue
                    kept_ids = [aid for aid in old_ids if aid not in removed_ids]
                    slot["auto_axes_ids"] = kept_ids
                    if not kept_ids:
                        slot["include_auto"] = False
                        if not slot.get("entries"):
                            popped = fig._guide_queue.pop(qkey, None)
                            if popped is not None:
                                for p in popped.get("proxies", ()):
                                    p._bind_id(None)

        keep_cmaps = (
            fig._collect_live_datashade_colormaps() if fig is not None else None
        )
        self._handle.clear_axes(self._id, keep_colormaps=keep_cmaps)
        valid_ids = {int(i) for i in self._handle.all_axes_ids()}

        if fig is not None:
            for attr, rec_attr in (
                ("_custom_arrow_axes", "_custom_arrows"),
                ("_fancy_arrow_axes", "_fancy_arrows"),
            ):
                tracked = getattr(fig, attr, None)
                if isinstance(tracked, list):
                    kept: list[Any] = []
                    for a in tracked:
                        aid = int(getattr(a, "_id", -1))
                        if aid in removed_ids or aid not in valid_ids:
                            if hasattr(a, rec_attr):
                                getattr(a, rec_attr).clear()
                        else:
                            kept.append(a)
                    setattr(fig, attr, kept)
        self._last_mappable = None
        self._insets.clear()
        self._data_insets.clear()
        for plist in self._panel_dict.values():
            plist.clear()
        for attr in ("_panels", "_twins", "_twin_axes", "_extra_twins"):
            lst = getattr(self, attr, None)
            if isinstance(lst, list):
                lst.clear()
        self._custom_arrows.clear()
        self._fancy_arrows.clear()
        self.lines.clear()
        self.collections.clear()
        self.patches.clear()
        self.texts.clear()
        self.containers.clear()
        self._labeled_handles.clear()
        self._last_legend_entries = None
        self._auto_inverted_x = False
        self._auto_inverted_y = False
        self._invert_x = False
        self._invert_y = False
        self._user_invert_x = False
        self._user_invert_y = False
        self._user_xlim = False
        self._user_ylim = False
        self._xlabel_visible = True
        self._ylabel_visible = True
        for _meta_k in (
            "title",
            "ltitle",
            "rtitle",
            "xlabel",
            "ylabel",
            "zlabel",
            "tlabel",
            "llabel",
            "rlabel",
            "titleloc",
            "titlepad",
            "xlabelpad",
            "ylabelpad",
            "suptitle",
            "figtitle",
            "abcpad",
            "xlim",
            "ylim",
            "xticks",
            "yticks",
            "xticklabels",
            "yticklabels",
            "xtickloc",
            "ytickloc",
            "xticklabelloc",
            "yticklabelloc",
            "xticklabelsize",
            "yticklabelsize",
            "xticklabelweight",
            "yticklabelweight",
        ):
            self._format_meta.pop(_meta_k, None)
        self._nested_container_hidden = False
        self._broken_axis_converted = False
        return self

    clear = cla

    def matplotlib_axes(
        self,
        *,
        projection: Any = None,
        dpi: float | None = None,
        apply_theme: bool = True,
        rect: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0),
        box: str = "plot",
        transparent: bool = True,
        keep_frame: bool = False,
        alpha: float = 1.0,
        **mpl_axes_kwargs: Any,
    ) -> Any:
        """Context manager yielding a Matplotlib/Cartopy/WCS `Axes` embedded seamlessly into this slot."""
        from .external import matplotlib_axes_context

        return matplotlib_axes_context(
            self,
            projection=projection,
            dpi=dpi,
            apply_theme=apply_theme,
            rect=rect,
            box=box,
            transparent=transparent,
            keep_frame=keep_frame,
            alpha=alpha,
            **mpl_axes_kwargs,
        )

    def embed_matplotlib(
        self,
        source: Any,
        *,
        dpi: float | None = None,
        box: str = "plot",
        transparent: bool = True,
        keep_frame: bool = False,
        alpha: float = 1.0,
    ) -> Axes:
        """Embed an existing Matplotlib `Figure`, `Axes`, or lazy builder `fn(mpl_fig)` into this slot."""
        from .external import embed_matplotlib

        return embed_matplotlib(
            self,
            source,
            dpi=dpi,
            box=box,
            transparent=transparent,
            keep_frame=keep_frame,
            alpha=alpha,
        )

    # ------------------------------------------------------------------
    # 3D Plotting Methods
    # ------------------------------------------------------------------

    def plot_surface(
        self,
        X: Any,
        Y: Any,
        Z: Any,
        *,
        cmap: str | None = None,
        colormap: str | None = None,
        vmin: float | None = None,
        vmax: float | None = None,
        wireframe: bool = False,
        alpha: float = 1.0,
        label: str | None = None,
    ) -> Mappable:
        """Plot a 3D surface on `(X, Y, Z)` and return a `Mappable`."""
        self._is_3d = True
        z_arr = np.asarray(Z, dtype=np.float64)
        mappable = self._record_mappable(z_arr, cmap or colormap, vmin, vmax)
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
        )
        return mappable

    def scatter3d(
        self,
        x: Any,
        y: Any,
        z: Any,
        *,
        s: Any = None,
        c: Any = None,
        color: str | None = None,
        cmap: str | None = None,
        colormap: str | None = None,
        vmin: float | None = None,
        vmax: float | None = None,
        alpha: float = 1.0,
        label: str | None = None,
    ) -> Mappable | Axes:
        """Plot 3D scatter markers."""
        self._is_3d = True
        c_values = None
        resolved_color = color
        if c is not None:
            if isinstance(c, str):
                resolved_color = c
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
        return mappable if mappable is not None else self

    def plot3d(
        self,
        x: Any,
        y: Any,
        z: Any,
        *,
        color: str | None = None,
        c: str | None = None,
        linewidth: float | None = None,
        lw: float | None = None,
        alpha: float = 1.0,
        label: str | None = None,
    ) -> Axes:
        """Plot a 3D polyline."""
        self._is_3d = True
        self._handle.add_line3d(
            self._id,
            x,
            y,
            z,
            color=color if color is not None else c,
            linewidth=linewidth if linewidth is not None else lw,
            alpha=float(alpha),
            label=label,
        )
        return self

    line3d = plot3d

    def plot_trisurf(
        self,
        vertices: Any,
        indices: Any = None,
        *,
        z: Any = None,
        triangles: Any = None,
        vertex_colors: Any = None,
        color: str | None = None,
        face_color: str | None = None,
        alpha: float = 1.0,
        label: str | None = None,
    ) -> Axes:
        """Plot a 3D triangle mesh (`plot_trisurf(vertices, indices)` or `(x, y, z=z, triangles=tris)`)."""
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
        return self

    mesh3d = plot_trisurf

    def bar3d(
        self,
        x: Any,
        y: Any,
        z: Any,
        dx: Any,
        dy: Any,
        dz: Any,
        **kwargs: Any,
    ) -> Any:
        """Render 3D rectangular prism bars using the native 3D mesh Z-buffer."""
        from . import plot3d as _plot3d

        return _plot3d.bar3d(self, x, y, z, dx, dy, dz, **kwargs)

    def quiver3d(
        self,
        X: Any,
        Y: Any,
        Z: Any,
        U: Any,
        V: Any,
        W: Any,
        **kwargs: Any,
    ) -> Any:
        """Render 3D vector arrows with shafts and arrowheads."""
        from . import plot3d as _plot3d

        return _plot3d.quiver3d(self, X, Y, Z, U, V, W, **kwargs)

    def contour3d(
        self,
        X: Any,
        Y: Any,
        Z: Any,
        **kwargs: Any,
    ) -> Any:
        """Render 3D contour isolines (with optional wall projection via `zdir`/`offset`)."""
        from . import plot3d as _plot3d

        return _plot3d.contour3d(self, X, Y, Z, **kwargs)

    def voxels(
        self,
        filled: Any,
        **kwargs: Any,
    ) -> Any:
        """Render exposed exterior faces of a 3D boolean voxel grid."""
        from . import plot3d as _plot3d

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
        """Configure the 3D camera elevation, azimuth, distance, FOV, and projection."""
        self._is_3d = True
        self._handle.set_camera3d(
            self._id,
            elev=elev,
            azim=azim,
            distance=distance,
            fov=fov,
            orthographic=orthographic,
        )
        return self

    # ------------------------------------------------------------------
    # UltraPlot `format(...)` & Matplotlib Setters
    # ------------------------------------------------------------------

    def format(
        self,
        *,
        title: str | None = None,
        centertitle: str | None = None,
        title_align: str | None = None,
        titleloc: str | None = None,
        titleabove: bool | None = None,
        ltitle: str | None = None,
        lefttitle: str | None = None,
        rtitle: str | None = None,
        righttitle: str | None = None,
        ultitle: str | None = None,
        upperlefttitle: str | None = None,
        uctitle: str | None = None,
        uppercentertitle: str | None = None,
        urtitle: str | None = None,
        upperrighttitle: str | None = None,
        lltitle: str | None = None,
        lowerlefttitle: str | None = None,
        lctitle: str | None = None,
        lowercentertitle: str | None = None,
        lrtitle: str | None = None,
        lowerrighttitle: str | None = None,
        xlabel: str | None = None,
        ylabel: str | None = None,
        zlabel: str | None = None,
        xlim: tuple[float, float] | None = None,
        ylim: tuple[float, float] | None = None,
        zlim: tuple[float, float] | None = None,
        xmin: float | None = None,
        xmax: float | None = None,
        ymin: float | None = None,
        ymax: float | None = None,
        xbounds: tuple[float, float] | None = None,
        ybounds: tuple[float, float] | None = None,
        inbounds: bool | None = None,
        xscale: Any = None,
        yscale: Any = None,
        zscale: Any = None,
        grid: bool | None = None,
        xgrid: bool | None = None,
        ygrid: bool | None = None,
        minor: bool | None = None,
        xminor: bool | None = None,
        yminor: bool | None = None,
        gridminor: bool | None = None,
        xgridminor: bool | None = None,
        ygridminor: bool | None = None,
        tickminor: bool | None = None,
        xtickminor: bool | None = None,
        ytickminor: bool | None = None,
        spines: Any = None,
        xrotation: float | None = None,
        yrotation: float | None = None,
        tick_rotation_x: float | None = None,
        tick_rotation_y: float | None = None,
        xloc: Any = None,
        yloc: Any = None,
        xtickloc: Any = None,
        ytickloc: Any = None,
        xticklabelloc: Any = None,
        yticklabelloc: Any = None,
        ticklabelloc: Any = None,
        tickdir: str | None = None,
        xtickdir: str | None = None,
        ytickdir: str | None = None,
        tickdirection: str | None = None,
        xtickdirection: str | None = None,
        ytickdirection: str | None = None,
        ticklen: float | str | None = None,
        xticklen: float | str | None = None,
        yticklen: float | str | None = None,
        tickminorlen: float | str | None = None,
        xtickminorlen: float | str | None = None,
        ytickminorlen: float | str | None = None,
        ticklenratio: float | None = None,
        xticklenratio: float | None = None,
        yticklenratio: float | None = None,
        tickwidth: float | str | None = None,
        xtickwidth: float | str | None = None,
        ytickwidth: float | str | None = None,
        linewidth: float | str | None = None,
        titlepad: float | str | None = None,
        abcpad: float | str | None = None,
        titleborder: bool | None = None,
        titlebbox: bool | None = None,
        abcborder: bool | None = None,
        abcbbox: bool | None = None,
        xspineloc: Any = None,
        yspineloc: Any = None,
        fontsize: float | str | None = None,
        labelsize: float | str | None = None,
        xlabelsize: float | str | None = None,
        ylabelsize: float | str | None = None,
        xlabelrotation: float | str | None = None,
        ylabelrotation: float | str | None = None,
        labelweight: str | None = None,
        labelcolor: str | None = None,
        xlabelcolor: str | None = None,
        ylabelcolor: str | None = None,
        color: str | None = None,
        xcolor: str | None = None,
        ycolor: str | None = None,
        ticklabelsize: float | str | None = None,
        xticklabelsize: float | str | None = None,
        yticklabelsize: float | str | None = None,
        abc: bool | str | None = None,
        abcloc: str | None = None,
        aspect: Any = None,
        xticks: Any = None,
        yticks: Any = None,
        xticklabels: Sequence[str] | None = None,
        yticklabels: Sequence[str] | None = None,
        xlocator: Any = None,
        ylocator: Any = None,
        xminorlocator: Any = None,
        yminorlocator: Any = None,
        xformatter: Any = None,
        yformatter: Any = None,
        facecolor: str | None = None,
        margin: float | None = None,
        xmargin: float | None = None,
        ymargin: float | None = None,
        cycle: Any = None,
        xreverse: bool | None = None,
        invert_x: bool | None = None,
        yreverse: bool | None = None,
        invert_y: bool | None = None,
        norm: Any = None,
        color_norm: Any = None,
        hatch: str | None = None,
        # Polar / Taylor convenience kwargs
        rlim: tuple[float, float] | None = None,
        rmin: float | None = None,
        rmax: float | None = None,
        r0: float | None = None,
        rlines: Any = None,
        rlabelpos: float | None = None,
        rborder: bool | None = None,
        rscale: str | None = None,
        theta0: float | str | None = None,
        thetadir: float | int | str | None = None,
        thetalim: tuple[float, float] | None = None,
        thetamin: float | None = None,
        thetamax: float | None = None,
        thetalines: Any = None,
        theta_step_deg: float | None = None,
        rgrid: bool | None = None,
        thetagrid: bool | None = None,
        rlabel: str | None = None,
        tlabel: str | None = None,
        llabel: str | None = None,
        alabel: str | None = None,
        blabel: str | None = None,
        clabel: str | None = None,
        thetalabel: str | None = None,
        corrlabel: str | None = None,
        thetaunit: str | None = None,
        quadrant: int | str | None = None,
        corrlocator: Any = None,
        corr_ticks: Sequence[float] | None = None,
        ref_std: float | None = None,
        refstd: float | None = None,
        show_rmsd: bool | None = None,
        # Geo convenience kwargs
        lon0: float | None = None,
        center_lon: float | None = None,
        lonlim: tuple[float, float] | None = None,
        latlim: tuple[float, float] | None = None,
        boundinglat: float | None = None,
        extent: Sequence[float] | None = None,
        lonlines: Any = None,
        lon_step: float | None = None,
        latlines: Any = None,
        lat_step: float | None = None,
        lonlocator: Any = None,
        latlocator: Any = None,
        lonminorlocator: Any = None,
        latminorlocator: Any = None,
        lonformatter: Any = None,
        latformatter: Any = None,
        lonticklen: float | str | None = None,
        latticklen: float | str | None = None,
        inlinelabels: bool | None = None,
        coast: bool | None = None,
        borders: bool | None = None,
        innerborders: bool | str | None = None,
        rivers: bool | None = None,
        lakes: bool | None = None,
        land: Any = None,
        landcolor: str | None = None,
        ocean: Any = None,
        oceancolor: str | None = None,
        coastcolor: str | None = None,
        bordercolor: str | None = None,
        innerborderscolor: str | None = None,
        rivercolor: str | None = None,
        lakecolor: str | None = None,
        longrid: bool | None = None,
        latgrid: bool | None = None,
        geogridminor: bool | None = None,
        labels: Any = None,
        lonlabels: Any = None,
        latlabels: Any = None,
        dms: bool | None = None,
        round: bool | None = None,
        round_boundary: bool | None = None,
        basemap: BasemapName | str | None = None,
        **extra_format_kwargs: Unpack[AxesExtraFormatKwargs],
    ) -> Axes:
        """Configure axes titles, limits, scales, ticks, grids, spines, and map features.

        Parameters
        ----------
        title, ltitle, rtitle, ultitle, urtitle : str, optional
            Outer or inset subplot titles.
        xlabel, ylabel, xlim, ylim, xbounds, ybounds : Any, optional
            Axis labels, data limits, and spine bounds.
        xscale, yscale : str or Scale, optional
            Axis scale (``"linear"``, ``"log"``, ``"symlog"``, ``"logit"``, …).
        xlocator, ylocator, xformatter, yformatter : Any, optional
            Tick locators and formatters (or shorthands like ``xlocator=0.5``, ``xformatter="%.1f"``).
        grid, gridminor, spines, facecolor, aspect : Any, optional
            Gridlines, spine visibility, background color, and aspect ratio.
        coast, borders, land, ocean, lonlim, latlim, labels, basemap : Any, optional
            Geographic map overlays, curated basemap presets, and graticule controls on geo projections.

        Returns
        -------
        Axes
            This axes for chaining.

        Example
        -------
        >>> fig, ax = plt.subplots(); ax.plot(x, y)
        >>> ax.format(title="Signal", xlabel="Time (s)", xlim=(0, 10), grid=True)
        """
        # Validate unit-bearing extra kwargs (e.g., xticklabelpad, labelpad, xlabelpad) so invalid objects raise TypeError
        for _pad_key in (
            "xticklabelpad",
            "yticklabelpad",
            "labelpad",
            "xlabelpad",
            "ylabelpad",
        ):
            if (
                _pad_key in extra_format_kwargs
                and extra_format_kwargs[_pad_key] is not None
            ):
                self._format_meta[_pad_key] = _coerce_unit_pt(
                    extra_format_kwargs[_pad_key]
                )

        # Record style metadata for UltraPlot aliases
        if titleabove is not None:
            self._format_meta["titleabove"] = bool(titleabove)
        if abcpad is not None:
            self._format_meta["abcpad"] = _coerce_unit_pt(abcpad)
        if labelweight is not None:
            self._format_meta["labelweight"] = str(labelweight)
        if inlinelabels is not None:
            self._format_meta["inlinelabels"] = bool(inlinelabels)
        if lonticklen is not None:
            self._format_meta["lonticklen"] = _coerce_unit_pt(lonticklen)
        if latticklen is not None:
            self._format_meta["latticklen"] = _coerce_unit_pt(latticklen)
        if lonminorlocator is not None:
            self._format_meta["lonminorlocator"] = lonminorlocator
        if latminorlocator is not None:
            self._format_meta["latminorlocator"] = latminorlocator
        if lonformatter is not None:
            self._format_meta["lonformatter"] = lonformatter
        if latformatter is not None:
            self._format_meta["latformatter"] = latformatter
        if xminorlocator is not None:
            self._format_meta["xminorlocator"] = xminorlocator
            self._minorlocator = xminorlocator
        if yminorlocator is not None:
            self._format_meta["yminorlocator"] = yminorlocator
            self._minorlocator = yminorlocator
        if extra_format_kwargs:
            for ek, ev in extra_format_kwargs.items():
                self._format_meta[ek] = ev

        # Resolve title and titleloc
        eff_title = title if title is not None else centertitle
        eff_title_align = title_align
        eff_ltitle = ltitle if ltitle is not None else lefttitle
        eff_rtitle = rtitle if rtitle is not None else righttitle
        eff_ultitle = ultitle if ultitle is not None else upperlefttitle
        eff_uctitle = uctitle if uctitle is not None else uppercentertitle
        eff_urtitle = urtitle if urtitle is not None else upperrighttitle
        eff_lltitle = lltitle if lltitle is not None else lowerlefttitle
        eff_lctitle = lctitle if lctitle is not None else lowercentertitle
        eff_lrtitle = lrtitle if lrtitle is not None else lowerrighttitle

        if titleloc is not None:
            tloc = str(titleloc).strip().lower()
            self._format_meta["titleloc"] = tloc
            if tloc in ("l", "left"):
                eff_title_align = "left"
            elif tloc in ("r", "right"):
                eff_title_align = "right"
            elif tloc in ("c", "center"):
                eff_title_align = "center"
            elif eff_title is not None:
                if tloc in ("ul", "upper left", "upper_left"):
                    eff_ultitle = eff_title
                    eff_title = None
                elif tloc in ("uc", "upper center", "upper_center"):
                    eff_uctitle = eff_title
                    eff_title = None
                elif tloc in ("ur", "upper right", "upper_right"):
                    eff_urtitle = eff_title
                    eff_title = None
                elif tloc in ("ll", "lower left", "lower_left"):
                    eff_lltitle = eff_title
                    eff_title = None
                elif tloc in ("lc", "lower center", "lower_center"):
                    eff_lctitle = eff_title
                    eff_title = None
                elif tloc in ("lr", "lower right", "lower_right"):
                    eff_lrtitle = eff_title
                    eff_title = None

        # Resolve xloc / yloc / xticklabelloc / yticklabelloc / ticklabelloc
        eff_xspineloc = xspineloc if xspineloc is not None else xloc
        eff_yspineloc = yspineloc if yspineloc is not None else yloc
        eff_xticklabelloc = xticklabelloc if xticklabelloc is not None else ticklabelloc
        eff_yticklabelloc = yticklabelloc if yticklabelloc is not None else ticklabelloc
        if eff_xticklabelloc is not None:
            self._format_meta["xticklabelloc"] = eff_xticklabelloc
        if eff_yticklabelloc is not None:
            self._format_meta["yticklabelloc"] = eff_yticklabelloc

        raw_xtickloc = xtickloc if xtickloc is not None else xloc
        raw_ytickloc = ytickloc if ytickloc is not None else yloc
        rust_x_tick_loc = _normalize_tick_side_for_rust(
            raw_xtickloc if raw_xtickloc is not None else eff_xticklabelloc, "x"
        )
        rust_y_tick_loc = _normalize_tick_side_for_rust(
            raw_ytickloc if raw_ytickloc is not None else eff_yticklabelloc, "y"
        )
        rust_xtick_loc = _normalize_tick_loc_for_rust(raw_xtickloc, "x")
        rust_ytick_loc = _normalize_tick_loc_for_rust(raw_ytickloc, "y")
        rust_xtick_label_loc = _normalize_tick_loc_for_rust(eff_xticklabelloc, "x")
        rust_ytick_label_loc = _normalize_tick_loc_for_rust(eff_yticklabelloc, "y")
        rust_x_spine_loc = _normalize_spine_loc_for_rust(eff_xspineloc)
        rust_y_spine_loc = _normalize_spine_loc_for_rust(eff_yspineloc)

        # Parse offset spine tuples: ("axes", frac) or ("outward", pt)
        pending_spine_offsets: list[tuple[str, float | None, float | None]] = []
        for _ax_k, _raw_sl, _explicit_tl in (
            ("x", eff_xspineloc, xtickloc),
            ("y", eff_yspineloc, ytickloc),
        ):
            if isinstance(_raw_sl, (tuple, list)) and len(_raw_sl) == 2:
                _okind = str(_raw_sl[0]).strip().lower()
                try:
                    _oval = float(_raw_sl[1])
                except (TypeError, ValueError):
                    _oval = None
                if _oval is not None and _okind in ("axes", "outward"):
                    if _ax_k == "y":
                        if _okind == "axes":
                            _oside = "left" if _oval < 0.5 else "right"
                        else:
                            _oside = "right" if self._is_twin_x else "left"
                        if _explicit_tl is None and rust_y_tick_loc is None:
                            rust_y_tick_loc = _oside
                    else:
                        if _okind == "axes":
                            _oside = "bottom" if _oval < 0.5 else "top"
                        else:
                            _oside = "top" if self._is_twin_y else "bottom"
                        if _explicit_tl is None and rust_x_tick_loc is None:
                            rust_x_tick_loc = _oside
                    self._spine_offsets[_oside] = (_okind, _oval)
                    if _okind == "axes":
                        pending_spine_offsets.append((_oside, _oval, None))
                    else:
                        pending_spine_offsets.append((_oside, None, _oval))

        # Handle xloc/xspineloc="none"/"neither" and yloc/yspineloc="none"/"neither"
        # using partial spine dicts so unrelated spines (e.g. top/right hidden via rc) are never re-enabled!
        _hide_x_ticks_from_loc = False
        _hide_y_ticks_from_loc = False
        if rust_x_spine_loc == "neither":
            if spines is None:
                spines = {"top": False, "bottom": False}
            elif isinstance(spines, dict):
                spines = dict(spines)
                spines["top"] = False
                spines["bottom"] = False
            self.spines["top"]._visible = False
            self.spines["bottom"]._visible = False
            if xloc is not None and str(xloc).strip().lower() in (
                "none",
                "neither",
                "off",
                "false",
            ):
                _hide_x_ticks_from_loc = True
        elif rust_x_spine_loc == "bottom":
            if spines is None:
                spines = {"bottom": True, "top": False}
            elif isinstance(spines, dict):
                spines = dict(spines)
                spines.setdefault("bottom", True)
                spines.setdefault("top", False)
            self.spines["bottom"]._visible = True
            self.spines["top"]._visible = False
        elif rust_x_spine_loc == "top":
            if spines is None:
                spines = {"top": True, "bottom": False}
            elif isinstance(spines, dict):
                spines = dict(spines)
                spines.setdefault("top", True)
                spines.setdefault("bottom", False)
            self.spines["top"]._visible = True
            self.spines["bottom"]._visible = False

        if rust_y_spine_loc == "neither":
            if spines is None:
                spines = {"left": False, "right": False}
            elif isinstance(spines, dict):
                spines = dict(spines)
                spines["left"] = False
                spines["right"] = False
            self.spines["left"]._visible = False
            self.spines["right"]._visible = False
            if yloc is not None and str(yloc).strip().lower() in (
                "none",
                "neither",
                "off",
                "false",
            ):
                _hide_y_ticks_from_loc = True
        elif rust_y_spine_loc == "left":
            if spines is None:
                spines = {"left": True, "right": False}
            elif isinstance(spines, dict):
                spines = dict(spines)
                spines.setdefault("left", True)
                spines.setdefault("right", False)
            self.spines["left"]._visible = True
            self.spines["right"]._visible = False
        elif rust_y_spine_loc == "right":
            if spines is None:
                spines = {"right": True, "left": False}
            elif isinstance(spines, dict):
                spines = dict(spines)
                spines.setdefault("right", True)
                spines.setdefault("left", False)
            self.spines["right"]._visible = True
            self.spines["left"]._visible = False

        # Resolve tick directions, lengths/ratios, widths/ratios, and fontsize/linewidth
        eff_tickdir = tickdir if tickdir is not None else tickdirection
        eff_xtickdir = (
            xtickdir
            if xtickdir is not None
            else (xtickdirection if xtickdirection is not None else eff_tickdir)
        )
        eff_ytickdir = (
            ytickdir
            if ytickdir is not None
            else (ytickdirection if ytickdirection is not None else eff_tickdir)
        )

        eff_xticklen = _coerce_unit_pt(xticklen if xticklen is not None else ticklen)
        eff_yticklen = _coerce_unit_pt(yticklen if yticklen is not None else ticklen)
        eff_xtickminorlen = _coerce_unit_pt(
            xtickminorlen if xtickminorlen is not None else tickminorlen
        )
        eff_ytickminorlen = _coerce_unit_pt(
            ytickminorlen if ytickminorlen is not None else tickminorlen
        )
        if eff_xticklen is not None:
            self._xticklen_pt = eff_xticklen
        if eff_yticklen is not None:
            self._yticklen_pt = eff_yticklen
        eff_xlen_ratio = xticklenratio if xticklenratio is not None else ticklenratio
        eff_ylen_ratio = yticklenratio if yticklenratio is not None else ticklenratio
        if eff_xlen_ratio is not None:
            self._format_meta["xticklenratio"] = float(eff_xlen_ratio)
        if eff_ylen_ratio is not None:
            self._format_meta["yticklenratio"] = float(eff_ylen_ratio)

        def _coerce_tickwidth_pt(val: Any) -> float | None:
            if val is None:
                return None
            if isinstance(val, str):
                s = val.strip().lower()
                if s.endswith("em"):
                    # Match UltraPlot's units(tickwidth) where em-widths convert via inches (em * font_size / 72)
                    # so strings like '5em' yield crisp sub-point ticks (~0.625pt) rather than 45pt solid blocks.
                    return float(
                        _units(
                            val,
                            numeric="in",
                            dest="in",
                            fontsize=float(rc["font.size"]),
                        )
                    )
            return _coerce_unit_pt(val)

        eff_lw_pt = _coerce_unit_pt(linewidth)
        eff_axes_lw_pt = _coerce_unit_pt(extra_format_kwargs.get("axeslinewidth"))
        if spines is None and (
            (eff_axes_lw_pt is not None and eff_axes_lw_pt <= 0.0)
            or (eff_lw_pt is not None and eff_lw_pt <= 0.0)
        ):
            spines = "none"
        eff_xtickwidth = _coerce_tickwidth_pt(
            xtickwidth if xtickwidth is not None else tickwidth
        )
        eff_ytickwidth = _coerce_tickwidth_pt(
            ytickwidth if ytickwidth is not None else tickwidth
        )
        if eff_xtickwidth is None and eff_lw_pt is not None:
            eff_xtickwidth = eff_lw_pt
        if eff_ytickwidth is None and eff_lw_pt is not None:
            eff_ytickwidth = eff_lw_pt
        if eff_xtickwidth is not None:
            self._xtickwidth_pt = eff_xtickwidth
        if eff_ytickwidth is not None:
            self._ytickwidth_pt = eff_ytickwidth
        xwr = extra_format_kwargs.get(
            "xtickwidthratio", extra_format_kwargs.get("tickwidthratio")
        )
        ywr = extra_format_kwargs.get(
            "ytickwidthratio", extra_format_kwargs.get("tickwidthratio")
        )
        if xwr is not None:
            self._format_meta["xtickwidthratio"] = float(xwr)
        if ywr is not None:
            self._format_meta["ytickwidthratio"] = float(ywr)

        eff_fontsize = _coerce_unit_pt(fontsize)
        eff_labelsize = labelsize if labelsize is not None else eff_fontsize
        eff_ticklabelsize = ticklabelsize if ticklabelsize is not None else eff_fontsize

        # Support geo lonlocator/latlocator as aliases for lonlines/latlines
        if lonlines is None and lonlocator is not None:
            lonlines = lonlocator
        if latlines is None and latlocator is not None:
            latlines = latlocator

        gx = xgrid if xgrid is not None else (grid if grid is not None else thetagrid)
        gy = ygrid if ygrid is not None else (grid if grid is not None else rgrid)
        gmx = xgridminor if xgridminor is not None else gridminor
        gmy = ygridminor if ygridminor is not None else gridminor
        eff_minor = tickminor if tickminor is not None else minor
        mx = (
            xminor
            if xminor is not None
            else (xtickminor if xtickminor is not None else eff_minor)
        )
        my = (
            yminor
            if yminor is not None
            else (ytickminor if ytickminor is not None else eff_minor)
        )
        ix = invert_x if invert_x is not None else xreverse
        iy = invert_y if invert_y is not None else yreverse
        if ix is not None:
            self._invert_x = bool(ix)
            self._user_invert_x = True
            self._auto_inverted_x = False
        if iy is not None:
            self._invert_y = bool(iy)
            self._user_invert_y = True
            self._auto_inverted_y = False
        if aspect is not None:
            self._user_aspect = True
        rot_x = tick_rotation_x if tick_rotation_x is not None else xrotation
        rot_y = tick_rotation_y if tick_rotation_y is not None else yrotation
        if rot_y is not None:
            self._yrotation = float(rot_y)
        marg_x = xmargin if xmargin is not None else margin
        marg_y = ymargin if ymargin is not None else margin
        resolved_norm = _unwrap_plotato_spec(
            color_norm if color_norm is not None else norm
        )

        def _resolve_scale_arg(sc: Any) -> Any:
            if sc is None:
                return None
            if isinstance(sc, tuple) and len(sc) >= 1 and isinstance(sc[0], str):
                try:
                    from .scales import Scale as _resolve_scale

                    return _unwrap_plotato_spec(_resolve_scale(*sc))
                except Exception:
                    return str(sc[0])
            return _unwrap_plotato_spec(sc)

        resolved_xscale = _resolve_scale_arg(xscale)
        resolved_yscale = _resolve_scale_arg(yscale)
        resolved_zscale = _resolve_scale_arg(zscale)
        resolved_cycle = resolve_cycle_spec(cycle)

        def _is_datetime_scale_spec(sc: Any) -> bool:
            if isinstance(sc, str):
                return sc.strip().lower() in ("datetime", "date")
            if isinstance(sc, dict):
                return str(sc.get("kind", "")).strip().lower() in ("datetime", "date")
            return False

        if _is_datetime_scale_spec(resolved_xscale):
            self._is_datetime_x = True
        if _is_datetime_scale_spec(resolved_yscale):
            self._is_datetime_y = True

        x_has_dt_scalar = (
            (
                xlim is not None
                and (
                    _mp_data.is_datetime_scalar(xlim[0])
                    or _mp_data.is_datetime_scalar(xlim[1])
                )
            )
            or _mp_data.is_datetime_scalar(xmin)
            or _mp_data.is_datetime_scalar(xmax)
            or (
                xbounds is not None
                and (
                    _mp_data.is_datetime_scalar(xbounds[0])
                    or _mp_data.is_datetime_scalar(xbounds[1])
                )
            )
        )
        y_has_dt_scalar = (
            (
                ylim is not None
                and (
                    _mp_data.is_datetime_scalar(ylim[0])
                    or _mp_data.is_datetime_scalar(ylim[1])
                )
            )
            or _mp_data.is_datetime_scalar(ymin)
            or _mp_data.is_datetime_scalar(ymax)
            or (
                ybounds is not None
                and (
                    _mp_data.is_datetime_scalar(ybounds[0])
                    or _mp_data.is_datetime_scalar(ybounds[1])
                )
            )
        )
        if x_has_dt_scalar:
            self._is_datetime_x = True
            if resolved_xscale is None:
                resolved_xscale = "datetime"
        if y_has_dt_scalar:
            self._is_datetime_y = True
            if resolved_yscale is None:
                resolved_yscale = "datetime"

        # Lazy layout lookup only when needed for partial xlim/ylim, xmin/xmax/ymin/ymax, or fallback locator/formatter
        cached_layout: dict[str, Any] | None = None

        def _get_ax_layout() -> dict[str, Any] | None:
            nonlocal cached_layout
            if cached_layout is None:
                try:
                    full_layout = json.loads(self._handle.layout_json())
                    cached_layout = _find_axes_layout_entry(full_layout, self._id)
                except Exception:
                    return None
            return cached_layout

        # Merge xlim/ylim (including partial None bounds resolved against displayed limits)
        # with xmin/xmax/ymin/ymax
        eff_xlim: tuple[float, float] | None = None
        if xlim is not None:
            x0_raw, x1_raw = xlim[0], xlim[1]
            if x0_raw is None or x1_raw is None:
                cur_x_lo, cur_x_hi = self.get_xlim()
                eff_xlim = (
                    _mp_data.coerce_coord_scalar(x0_raw)
                    if x0_raw is not None
                    else float(cur_x_lo),
                    _mp_data.coerce_coord_scalar(x1_raw)
                    if x1_raw is not None
                    else float(cur_x_hi),
                )
            else:
                eff_xlim = (
                    _mp_data.coerce_coord_scalar(x0_raw),
                    _mp_data.coerce_coord_scalar(x1_raw),
                )

        eff_ylim: tuple[float, float] | None = None
        if ylim is not None:
            y0_raw, y1_raw = ylim[0], ylim[1]
            if y0_raw is None or y1_raw is None:
                cur_y_lo, cur_y_hi = self.get_ylim()
                eff_ylim = (
                    _mp_data.coerce_coord_scalar(y0_raw)
                    if y0_raw is not None
                    else float(cur_y_lo),
                    _mp_data.coerce_coord_scalar(y1_raw)
                    if y1_raw is not None
                    else float(cur_y_hi),
                )
            else:
                eff_ylim = (
                    _mp_data.coerce_coord_scalar(y0_raw),
                    _mp_data.coerce_coord_scalar(y1_raw),
                )

        eff_xbounds: tuple[float, float] | None = (
            (
                _mp_data.coerce_coord_scalar(xbounds[0]),
                _mp_data.coerce_coord_scalar(xbounds[1]),
            )
            if xbounds is not None
            else None
        )
        eff_ybounds: tuple[float, float] | None = (
            (
                _mp_data.coerce_coord_scalar(ybounds[0]),
                _mp_data.coerce_coord_scalar(ybounds[1]),
            )
            if ybounds is not None
            else None
        )

        if eff_xlim is None and (xmin is not None or xmax is not None):
            ax_lay = _get_ax_layout()
            cur_x = (
                ax_lay.get("x_bounds", [0.0, 1.0]) if ax_lay is not None else [0.0, 1.0]
            )
            eff_xlim = (float(cur_x[0]), float(cur_x[1]))
        if eff_xlim is not None and (xmin is not None or xmax is not None):
            eff_xlim = (
                _mp_data.coerce_coord_scalar(xmin) if xmin is not None else eff_xlim[0],
                _mp_data.coerce_coord_scalar(xmax) if xmax is not None else eff_xlim[1],
            )

        if eff_ylim is None and (ymin is not None or ymax is not None):
            ax_lay = _get_ax_layout()
            cur_y = (
                ax_lay.get("y_bounds", [0.0, 1.0]) if ax_lay is not None else [0.0, 1.0]
            )
            eff_ylim = (float(cur_y[0]), float(cur_y[1]))
        if eff_ylim is not None and (ymin is not None or ymax is not None):
            eff_ylim = (
                _mp_data.coerce_coord_scalar(ymin) if ymin is not None else eff_ylim[0],
                _mp_data.coerce_coord_scalar(ymax) if ymax is not None else eff_ylim[1],
            )

        # Route Ternary vertex labels before polar configuration
        if self._is_ternary:
            eff_tlab = tlabel if tlabel is not None else alabel
            eff_llab = llabel if llabel is not None else blabel
            eff_rlab = rlabel if rlabel is not None else clabel
            if eff_tlab is not None:
                self.set_tlabel(eff_tlab)
            if eff_llab is not None:
                self.set_llabel(eff_llab)
            if eff_rlab is not None:
                self.set_rlabel(eff_rlab)

        # Route Polar configuration directly to Rust `configure_polar`
        eff_polar_rlabel = None if self._is_ternary else rlabel
        eff_theta0 = _parse_polar_theta0(theta0)
        eff_thetadir = _parse_polar_thetadir(thetadir)
        eff_thetalim: tuple[float, float] | None = (
            (float(thetalim[0]), float(thetalim[1])) if thetalim is not None else None
        )
        if thetamin is not None or thetamax is not None:
            if eff_thetalim is not None:
                eff_thetalim = (
                    float(thetamin) if thetamin is not None else eff_thetalim[0],
                    float(thetamax) if thetamax is not None else eff_thetalim[1],
                )
            else:
                eff_thetalim = (
                    float(thetamin) if thetamin is not None else 0.0,
                    float(thetamax) if thetamax is not None else 360.0,
                )
        eff_r_scale_log = _parse_polar_rscale(rscale)
        eff_theta_step = _coerce_step_deg(
            theta_step_deg if theta_step_deg is not None else thetalines
        )
        if any(
            v is not None
            for v in (
                eff_theta0,
                eff_thetadir,
                eff_thetalim,
                r0,
                rlabelpos,
                rborder,
                eff_r_scale_log,
                eff_theta_step,
                thetalabel,
                eff_polar_rlabel,
            )
        ):
            self._handle.configure_polar(
                self._id,
                theta0_deg=eff_theta0,
                theta_dir=eff_thetadir,
                thetalim=eff_thetalim,
                r0=float(r0) if r0 is not None else None,
                r_label_pos_deg=float(rlabelpos) if rlabelpos is not None else None,
                show_r_border=bool(rborder) if rborder is not None else None,
                r_scale_log=eff_r_scale_log,
                theta_step_deg=eff_theta_step,
                theta_label=str(thetalabel) if thetalabel is not None else None,
                r_label=str(eff_polar_rlabel) if eff_polar_rlabel is not None else None,
            )

        # Apply Taylor / Geo / Globe3D projection updates when relevant kwargs are passed
        eff_center_lon = (
            float(center_lon)
            if center_lon is not None
            else (float(lon0) if lon0 is not None else None)
        )
        eff_lonlim: tuple[float, float] | None = (
            (float(lonlim[0]), float(lonlim[1])) if lonlim is not None else None
        )
        eff_latlim: tuple[float, float] | None = (
            (float(latlim[0]), float(latlim[1])) if latlim is not None else None
        )
        if extent is not None and len(extent) == 4:
            if eff_lonlim is None:
                eff_lonlim = (float(extent[0]), float(extent[1]))
            if eff_latlim is None:
                eff_latlim = (float(extent[2]), float(extent[3]))
        eff_lon_step = _coerce_step_deg(lon_step if lon_step is not None else lonlines)
        eff_lat_step = _coerce_step_deg(lat_step if lat_step is not None else latlines)
        eff_round = round_boundary if round_boundary is not None else round
        eff_geo_minor = geogridminor if geogridminor is not None else gridminor
        show_geo_labels, show_lon_labels, show_lat_labels = _parse_geo_labels(
            labels, lonlabels, latlabels
        )
        eff_geo_ocean = _resolve_geo_color_arg(
            ocean, oceancolor, str(rc.get("ocean.color", "#cfe5f5") or "#cfe5f5")
        )
        eff_geo_land = _resolve_geo_color_arg(
            land, landcolor, str(rc.get("land.color", "#eae4d8") or "#eae4d8")
        )
        eff_innerborders: bool | None
        eff_innerborders_color: str | None
        if isinstance(innerborders, str):
            if innerborders.strip().lower() in ("none", "false", ""):
                eff_innerborders = False
                eff_innerborders_color = innerborderscolor
            else:
                eff_innerborders = True
                eff_innerborders_color = (
                    innerborderscolor if innerborderscolor is not None else innerborders
                )
        elif innerborders is not None:
            eff_innerborders = bool(innerborders)
            eff_innerborders_color = innerborderscolor
        else:
            eff_innerborders = True if innerborderscolor is not None else None
            eff_innerborders_color = innerborderscolor

        has_geo_kwargs = any(
            v is not None
            for v in (
                eff_center_lon,
                coast,
                longrid,
                latgrid,
                eff_geo_ocean,
                eff_geo_land,
                borders,
                eff_innerborders,
                rivers,
                eff_lonlim,
                eff_latlim,
                boundinglat,
                eff_lon_step,
                eff_lat_step,
                show_geo_labels,
                show_lon_labels,
                show_lat_labels,
                dms,
                lakes,
                eff_round,
                geogridminor,
                coastcolor,
                bordercolor,
                eff_innerborders_color,
                rivercolor,
                lakecolor,
            )
        )
        eff_quadrant = _parse_taylor_quadrant(quadrant)
        eff_ref_std = ref_std if ref_std is not None else refstd
        eff_corr_ticks = _parse_taylor_corr_ticks(
            corr_ticks if corr_ticks is not None else corrlocator
        )
        has_taylor_kwargs = any(
            v is not None
            for v in (
                eff_quadrant,
                eff_ref_std,
                show_rmsd,
                rlim,
                rmin,
                rmax,
                eff_corr_ticks,
                thetaunit,
                corrlabel,
            )
        )

        if basemap is not None:
            self._handle.set_basemap(self._id, str(basemap))

        if has_geo_kwargs or has_taylor_kwargs:
            proj_name = self.projection

            if proj_name == "taylor" and has_taylor_kwargs:
                new_std_max: float | None = None
                if rlim is not None:
                    new_std_max = float(rlim[1])
                elif rmax is not None:
                    new_std_max = float(rmax)
                self._handle.configure_taylor(
                    self._id,
                    quadrant=eff_quadrant,
                    ref_std=float(eff_ref_std) if eff_ref_std is not None else None,
                    show_rmsd=bool(show_rmsd) if show_rmsd is not None else None,
                    std_max=new_std_max,
                    corr_ticks=eff_corr_ticks,
                    theta_unit=str(thetaunit) if thetaunit is not None else None,
                    corr_label=str(corrlabel) if corrlabel is not None else None,
                )
            elif rlim is not None or rmin is not None or rmax is not None:
                if eff_ylim is None:
                    if rlim is not None:
                        eff_ylim = (float(rlim[0]), float(rlim[1]))
                    else:
                        r_lo = float(rmin) if rmin is not None else 0.0
                        r_hi = float(rmax) if rmax is not None else 1.0
                        eff_ylim = (r_lo, r_hi)

            if proj_name == "geo" and has_geo_kwargs:
                show_grat = (
                    bool(longrid or latgrid)
                    if (longrid is not None or latgrid is not None)
                    else None
                )
                self._handle.configure_geo(
                    self._id,
                    center_lon=eff_center_lon,
                    show_coastlines=bool(coast) if coast is not None else None,
                    show_graticules=show_grat,
                    ocean_color=eff_geo_ocean,
                    land_color=eff_geo_land,
                    show_borders=bool(borders) if borders is not None else None,
                    show_rivers=bool(rivers) if rivers is not None else None,
                    lonlim=eff_lonlim,
                    latlim=eff_latlim,
                    boundinglat=float(boundinglat) if boundinglat is not None else None,
                    lon_step=eff_lon_step,
                    lat_step=eff_lat_step,
                    show_labels=show_geo_labels,
                    show_lon_labels=show_lon_labels,
                    show_lat_labels=show_lat_labels,
                    dms=bool(dms) if dms is not None else None,
                    show_lakes=bool(lakes) if lakes is not None else None,
                    round_boundary=bool(eff_round) if eff_round is not None else None,
                    show_minor_graticules=(
                        bool(eff_geo_minor) if eff_geo_minor is not None else None
                    ),
                    coast_color=str(coastcolor) if coastcolor is not None else None,
                    border_color=str(bordercolor) if bordercolor is not None else None,
                    river_color=str(rivercolor) if rivercolor is not None else None,
                    lake_color=str(lakecolor) if lakecolor is not None else None,
                    innerborders=eff_innerborders,
                    innerborders_color=(
                        str(eff_innerborders_color)
                        if eff_innerborders_color is not None
                        else None
                    ),
                )
                # Synchronize Cartopy-compatible gridliner proxy & invoke _toggle_gridliner_labels
                # once per axis (lon/x and lat/y) for UltraPlot geo parity.
                gl = self.gridlines_major
                if lonlocator is not None:
                    gl.xlocator = lonlocator
                if latlocator is not None:
                    gl.ylocator = latlocator
                bflags = self._border_flags()
                has_multi = (
                    self._figure is not None
                    and len(getattr(self._figure, "_axes", ())) > 1
                )
                lbl_tok = (
                    str(labels).strip().lower() if isinstance(labels, str) else None
                )
                if lbl_tok in ("both", "all"):
                    top_on = bflags["top"] if has_multi else True
                    bot_on = bflags["bottom"] if has_multi else True
                    left_on = bflags["left"] if has_multi else True
                    right_on = bflags["right"] if has_multi else True
                elif labels is True or show_geo_labels is True:
                    top_on = False
                    bot_on = bflags["bottom"] if has_multi else True
                    left_on = bflags["left"] if has_multi else True
                    right_on = False
                elif labels is False or show_geo_labels is False:
                    top_on = bot_on = left_on = right_on = False
                else:
                    top_on = gl.top_labels
                    bot_on = gl.bottom_labels
                    left_on = gl.left_labels
                    right_on = gl.right_labels
                if lonlabels is not None:
                    lon_tok = (
                        str(lonlabels).strip().lower()
                        if isinstance(lonlabels, str)
                        else None
                    )
                    if lon_tok in ("both", "all"):
                        top_on = bflags["top"] if has_multi else True
                        bot_on = bflags["bottom"] if has_multi else True
                    elif lon_tok in ("t", "top"):
                        top_on = bflags["top"] if has_multi else True
                        bot_on = False
                    elif lon_tok in ("b", "bottom") or lonlabels is True:
                        bot_on = bflags["bottom"] if has_multi else True
                    elif lonlabels is False:
                        top_on = bot_on = False
                if latlabels is not None:
                    lat_tok = (
                        str(latlabels).strip().lower()
                        if isinstance(latlabels, str)
                        else None
                    )
                    if lat_tok in ("both", "all"):
                        left_on = bflags["left"] if has_multi else True
                        right_on = bflags["right"] if has_multi else True
                    elif lat_tok in ("r", "right"):
                        right_on = bflags["right"] if has_multi else True
                        left_on = False
                    elif lat_tok in ("l", "left") or latlabels is True:
                        left_on = bflags["left"] if has_multi else True
                    elif latlabels is False:
                        left_on = right_on = False
                self._toggle_gridliner_labels(top=top_on, bottom=bot_on)
                self._toggle_gridliner_labels(left=left_on, right=right_on)
                # Keep Rust x_bounds/y_bounds synced with geo lonlim/latlim on geo insets
                # so host zoom indicator rectangles map to the exact (lonlim, latlim) box.
                if self._is_inset:
                    if eff_lonlim is not None and eff_xlim is None:
                        eff_xlim = eff_lonlim
                    if eff_latlim is not None and eff_ylim is None:
                        eff_ylim = eff_latlim
            elif proj_name == "globe3d" and any(
                v is not None
                for v in (
                    coast,
                    borders,
                    rivers,
                    land,
                    landcolor,
                    ocean,
                    oceancolor,
                    longrid,
                    latgrid,
                )
            ):
                spec_axes = None
                try:
                    spec_doc = json.loads(self._handle.to_json())
                    spec_axes = self._find_ax_spec_in_doc(spec_doc, self._id)
                except Exception:
                    spec_axes = None
                proj_obj = (
                    spec_axes.get("projection") if isinstance(spec_axes, dict) else None
                )
                g_cfg = (
                    proj_obj["Globe3D"]
                    if isinstance(proj_obj, dict) and "Globe3D" in proj_obj
                    else {}
                )
                cam = g_cfg.get("camera") or {}
                show_grat = (
                    bool(longrid or latgrid)
                    if (longrid is not None or latgrid is not None)
                    else bool(g_cfg.get("show_graticules", True))
                )
                globe_ocean = (
                    eff_geo_ocean
                    if eff_geo_ocean is not None
                    else _color_obj_to_hex(g_cfg.get("ocean_color"))
                )
                globe_land = (
                    eff_geo_land
                    if eff_geo_land is not None
                    else _color_obj_to_hex(g_cfg.get("land_color"))
                )
                self._handle.set_axes_projection_globe(
                    self._id,
                    elev=cam.get("elev_deg"),
                    azim=cam.get("azim_deg"),
                    distance=cam.get("distance"),
                    show_coastlines=bool(coast)
                    if coast is not None
                    else bool(g_cfg.get("show_coastlines", True)),
                    show_graticules=show_grat,
                    ocean_color=globe_ocean,
                    land_color=globe_land,
                    show_borders=bool(borders)
                    if borders is not None
                    else bool(g_cfg.get("show_borders", False)),
                    show_rivers=bool(rivers)
                    if rivers is not None
                    else bool(g_cfg.get("show_rivers", False)),
                )
            elif has_geo_kwargs:
                import warnings as _warnings

                _warnings.warn(
                    "Ignoring geographic formatting keyword(s) on non-geographic axes.",
                    UserWarning,
                    stacklevel=2,
                )

        # Route live declarative Rust LocatorSpec / FormatterSpec when available;
        # fall back to eager Python evaluation only for callables/formatters without a Rust spec.
        eff_xticks: Any = xticks
        eff_yticks: Any = yticks
        if eff_yticks is None and rlines is not None:
            if isinstance(rlines, (int, float, np.integer, np.floating)):
                step_r = float(rlines)
                if step_r > 0.0:
                    r_lo_lim, r_hi_lim = (
                        (float(rlim[0]), float(rlim[1]))
                        if rlim is not None
                        else (
                            eff_ylim
                            if eff_ylim is not None
                            else (0.0, float(rmax) if rmax is not None else 1.0)
                        )
                    )
                    k0 = int(np.ceil((r_lo_lim - 1e-9) / step_r))
                    k1 = int(np.floor((r_hi_lim + 1e-9) / step_r))
                    eff_yticks = [
                        float(np.round(k * step_r, 10)) for k in range(k0, k1 + 1)
                    ]
            elif isinstance(rlines, (list, tuple, np.ndarray)):
                eff_yticks = [
                    float(v) for v in np.asarray(rlines, dtype=np.float64).ravel()
                ]
        eff_xticklabels: list[str] | None = (
            list(xticklabels) if xticklabels is not None else None
        )
        eff_yticklabels: list[str] | None = (
            list(yticklabels) if yticklabels is not None else None
        )
        eff_x_locator: Any = None
        eff_y_locator: Any = None
        eff_x_formatter: Any = None
        eff_y_formatter: Any = None
        loc_x_obj: Any = None
        loc_y_obj: Any = None

        if eff_xticks is None and xlocator is not None:
            eff_x_locator, loc_x_obj = _extract_locator_spec(xlocator)
            if eff_x_locator is None and loc_x_obj is not None:
                if eff_xlim is not None:
                    lo_x, hi_x = eff_xlim
                else:
                    ax_lay = _get_ax_layout()
                    bx = (
                        ax_lay.get("x_bounds", [0.0, 1.0])
                        if ax_lay is not None
                        else [0.0, 1.0]
                    )
                    lo_x, hi_x = float(bx[0]), float(bx[1])
                eff_xticks = [float(v) for v in loc_x_obj.tick_values(lo_x, hi_x)]

        if eff_yticks is None and ylocator is not None:
            eff_y_locator, loc_y_obj = _extract_locator_spec(ylocator)
            if eff_y_locator is None and loc_y_obj is not None:
                if eff_ylim is not None:
                    lo_y, hi_y = eff_ylim
                else:
                    ax_lay = _get_ax_layout()
                    by = (
                        ax_lay.get("y_bounds", [0.0, 1.0])
                        if ax_lay is not None
                        else [0.0, 1.0]
                    )
                    lo_y, hi_y = float(by[0]), float(by[1])
                eff_yticks = [float(v) for v in loc_y_obj.tick_values(lo_y, hi_y)]

        if eff_xticklabels is None and xformatter is not None:
            eff_x_formatter, fmt_x_obj = _extract_formatter_spec(xformatter)
            if eff_x_formatter is None and fmt_x_obj is not None:
                if eff_xticks is not None:
                    x_vals = [float(v) for v in eff_xticks]
                elif loc_x_obj is not None:
                    if eff_xlim is not None:
                        lo_x, hi_x = eff_xlim
                    else:
                        ax_lay = _get_ax_layout()
                        bx = (
                            ax_lay.get("x_bounds", [0.0, 1.0])
                            if ax_lay is not None
                            else [0.0, 1.0]
                        )
                        lo_x, hi_x = float(bx[0]), float(bx[1])
                    x_vals = [float(v) for v in loc_x_obj.tick_values(lo_x, hi_x)]
                else:
                    ax_lay = _get_ax_layout()
                    maj = ((ax_lay or {}).get("x_ticks") or {}).get("major") or []
                    x_vals = [float(t["value"]) for t in maj]
                eff_xticklabels = fmt_x_obj.format_ticks(x_vals)

        if eff_yticklabels is None and yformatter is not None:
            eff_y_formatter, fmt_y_obj = _extract_formatter_spec(yformatter)
            if eff_y_formatter is None and fmt_y_obj is not None:
                if eff_yticks is not None:
                    y_vals = [float(v) for v in eff_yticks]
                elif loc_y_obj is not None:
                    if eff_ylim is not None:
                        lo_y, hi_y = eff_ylim
                    else:
                        ax_lay = _get_ax_layout()
                        by = (
                            ax_lay.get("y_bounds", [0.0, 1.0])
                            if ax_lay is not None
                            else [0.0, 1.0]
                        )
                        lo_y, hi_y = float(by[0]), float(by[1])
                    y_vals = [float(v) for v in loc_y_obj.tick_values(lo_y, hi_y)]
                else:
                    ax_lay = _get_ax_layout()
                    maj = ((ax_lay or {}).get("y_ticks") or {}).get("major") or []
                    y_vals = [float(t["value"]) for t in maj]
                eff_yticklabels = fmt_y_obj.format_ticks(y_vals)

        eff_abc: str | None = None
        if abc is False:
            eff_abc = ""
        elif abc is True:
            rc_abc = rc["abc"]
            eff_abc = str(rc_abc) if isinstance(rc_abc, str) and rc_abc else "a."
        elif abc is not None:
            eff_abc = str(abc)

        # Unpack tuple/list title (e.g. from SubplotGrid.format(title=("A", "B")))
        if isinstance(eff_title, (tuple, list)):
            ax_idx = max(0, self.number - 1)
            if ax_idx < len(eff_title):
                eff_title = str(eff_title[ax_idx])
            elif len(eff_title) > 0:
                eff_title = str(eff_title[0])
            else:
                eff_title = None

        # Cache formatted metadata for Matplotlib-compatible getters
        if eff_title is not None:
            self._format_meta["title"] = str(eff_title)
        if xticklabelloc is not None:
            self._format_meta["xticklabelloc"] = xticklabelloc
        if yticklabelloc is not None:
            self._format_meta["yticklabelloc"] = yticklabelloc
        if xtickloc is not None:
            self._format_meta["xtickloc"] = xtickloc
        if ytickloc is not None:
            self._format_meta["ytickloc"] = ytickloc
        if eff_ltitle is not None:
            self._format_meta["ltitle"] = str(eff_ltitle)
        if eff_rtitle is not None:
            self._format_meta["rtitle"] = str(eff_rtitle)
        if xlabel is not None:
            self._format_meta["xlabel"] = str(xlabel)
        if ylabel is not None:
            self._format_meta["ylabel"] = str(ylabel)
        if eff_xlim is not None:
            lo_x_lim, hi_x_lim = eff_xlim
            if (
                math.isfinite(lo_x_lim)
                and math.isfinite(hi_x_lim)
                and lo_x_lim > hi_x_lim
            ):
                eff_xlim = (hi_x_lim, lo_x_lim)
                if ix is None:
                    ix = True
                    self._invert_x = True
                    self._auto_inverted_x = True
            elif (
                math.isfinite(lo_x_lim)
                and math.isfinite(hi_x_lim)
                and lo_x_lim < hi_x_lim
                and ix is None
            ):
                ix = False
                self._invert_x = False
                self._auto_inverted_x = False
                self._user_invert_x = False
            self._format_meta["xlim"] = eff_xlim
            self._user_xlim = True
        if eff_ylim is not None:
            lo_y_lim, hi_y_lim = eff_ylim
            if (
                math.isfinite(lo_y_lim)
                and math.isfinite(hi_y_lim)
                and lo_y_lim > hi_y_lim
            ):
                eff_ylim = (hi_y_lim, lo_y_lim)
                if iy is None:
                    iy = True
                    self._invert_y = True
                    self._auto_inverted_y = True
            elif (
                math.isfinite(lo_y_lim)
                and math.isfinite(hi_y_lim)
                and lo_y_lim < hi_y_lim
                and iy is None
            ):
                iy = False
                self._invert_y = False
                self._auto_inverted_y = False
                self._user_invert_y = False
            self._format_meta["ylim"] = eff_ylim
            self._user_ylim = True
        if eff_xticks is not None and not isinstance(
            eff_xticks, (int, float, np.number)
        ):
            try:
                coerced_xt = [_mp_data.coerce_coord_scalar(v) for v in eff_xticks]
                eff_xticks = coerced_xt
                self._format_meta["xticks"] = coerced_xt
            except Exception:
                pass
        if eff_yticks is not None and not isinstance(
            eff_yticks, (int, float, np.number)
        ):
            try:
                coerced_yt = [_mp_data.coerce_coord_scalar(v) for v in eff_yticks]
                eff_yticks = coerced_yt
                self._format_meta["yticks"] = coerced_yt
            except Exception:
                pass
        if eff_xticklabels is not None:
            self._format_meta["xticklabels"] = list(eff_xticklabels)
        if eff_yticklabels is not None:
            self._format_meta["yticklabels"] = list(eff_yticklabels)

        # Handle scalar xticks/yticks (UltraPlot step shorthand like xticks=0.1)
        if isinstance(eff_xticks, (int, float, np.number)) and not isinstance(
            eff_xticks, bool
        ):
            step_x = float(eff_xticks)
            if step_x > 0.0 and eff_x_locator is None:
                eff_x_locator = {"kind": "multiple", "base": step_x}
            eff_xticks = None
        if isinstance(eff_yticks, (int, float, np.number)) and not isinstance(
            eff_yticks, bool
        ):
            step_y = float(eff_yticks)
            if step_y > 0.0 and eff_y_locator is None:
                eff_y_locator = {"kind": "multiple", "base": step_y}
            eff_yticks = None

        # Hide ticks when xloc="none"/"neither" or yloc="none"/"neither"
        if _hide_x_ticks_from_loc and eff_xticks is None:
            eff_xticks = []
        if _hide_y_ticks_from_loc and eff_yticks is None:
            eff_yticks = []

        # Guard non-positive tick widths (Rust requires positive finite tick_width_pt)
        if eff_xtickwidth is not None and eff_xtickwidth <= 0.0:
            eff_xticklen = 0.0
            eff_xtickwidth = None
        if eff_ytickwidth is not None and eff_ytickwidth <= 0.0:
            eff_yticklen = 0.0
            eff_ytickwidth = None

        eff_facecolor = _coerce_single_color(
            facecolor if facecolor is not None else extra_format_kwargs.get("fc")
        )
        if eff_facecolor is not None:
            self._facecolor = str(eff_facecolor)

        eff_grid_ls = extra_format_kwargs.get("gridlinestyle")
        eff_grid_lw = extra_format_kwargs.get("gridlinewidth")
        eff_grid_alpha = extra_format_kwargs.get("gridalpha")
        eff_title_weight = extra_format_kwargs.get("titleweight")
        eff_title_color = _coerce_single_color(extra_format_kwargs.get("titlecolor"))
        eff_label_pad = _coerce_unit_pt(extra_format_kwargs.get("labelpad"))
        eff_label_pad_x = _coerce_unit_pt(extra_format_kwargs.get("xlabelpad"))
        if eff_label_pad_x is None:
            eff_label_pad_x = eff_label_pad
        eff_label_pad_y = _coerce_unit_pt(extra_format_kwargs.get("ylabelpad"))
        if eff_label_pad_y is None:
            eff_label_pad_y = eff_label_pad
        eff_abc_size = _coerce_fontsize_pt(extra_format_kwargs.get("abcsize"))
        eff_abc_color = _coerce_single_color(extra_format_kwargs.get("abccolor"))
        eff_spine_lw_raw = (
            eff_axes_lw_pt
            if eff_axes_lw_pt is not None
            else (
                eff_lw_pt
                if eff_lw_pt is not None
                else _coerce_unit_pt(extra_format_kwargs.get("lw"))
            )
        )
        eff_spine_lw = (
            eff_spine_lw_raw
            if (eff_spine_lw_raw is not None and eff_spine_lw_raw > 0.0)
            else None
        )

        eff_grid_color = (
            _coerce_single_color(extra_format_kwargs.get("gridcolor"))
            if extra_format_kwargs.get("gridcolor") is not None
            else None
        )
        ax_theme_ov: dict[str, Any] = {}
        if extra_format_kwargs.get("titlesize") is not None:
            ts_pt = _coerce_fontsize_pt(extra_format_kwargs.get("titlesize"))
            if ts_pt is not None:
                ax_theme_ov["title_size"] = ts_pt
        if extra_format_kwargs.get("abcweight") is not None:
            ax_theme_ov["abc_weight"] = str(extra_format_kwargs.get("abcweight"))
        if extra_format_kwargs.get("suptitlesize") is not None:
            sts_pt = _coerce_fontsize_pt(extra_format_kwargs.get("suptitlesize"))
            if sts_pt is not None:
                ax_theme_ov["suptitle_size"] = sts_pt
        if extra_format_kwargs.get("suptitleweight") is not None:
            ax_theme_ov["suptitle_weight"] = str(
                extra_format_kwargs.get("suptitleweight")
            )
        if extra_format_kwargs.get("suptitlepad") is not None:
            stp_pt = _coerce_unit_pt(extra_format_kwargs.get("suptitlepad"))
            if stp_pt is not None:
                ax_theme_ov["suptitle_pad"] = stp_pt
        if ax_theme_ov:
            self._handle.set_theme_override(ax_theme_ov)
        if extra_format_kwargs.get("text_mode") is not None:
            _tm = extra_format_kwargs.get("text_mode")
            if self._figure is not None:
                self._figure.set_text_mode(_tm)
            else:
                self._handle.set_text_mode(str(_tm))
        if extra_format_kwargs.get("typst_preamble") is not None:
            _tp = extra_format_kwargs.get("typst_preamble")
            if self._figure is not None:
                self._figure.set_typst_preamble(_tp)
            else:
                self._handle.set_typst_preamble(None if _tp is None else str(_tp))

        _fmt_call_kw: dict[str, Any] = dict(
            title=eff_title,
            title_align=eff_title_align,
            xlabel=xlabel,
            ylabel=ylabel,
            zlabel=zlabel,
            xlim=eff_xlim,
            ylim=eff_ylim,
            zlim=(float(zlim[0]), float(zlim[1])) if zlim is not None else None,
            xscale=resolved_xscale,
            yscale=resolved_yscale,
            zscale=resolved_zscale,
            invert_x=ix,
            invert_y=iy,
            aspect=aspect,
            grid_x=bool(gx) if gx is not None else None,
            grid_y=bool(gy) if gy is not None else None,
            minor_ticks_x=bool(mx) if mx is not None else None,
            minor_ticks_y=bool(my) if my is not None else None,
            spines=spines,
            xticks=eff_xticks,
            yticks=eff_yticks,
            xticklabels=eff_xticklabels,
            yticklabels=eff_yticklabels,
            tick_rotation_x=float(rot_x) if rot_x is not None else None,
            facecolor=eff_facecolor,
            margin_x=float(marg_x) if marg_x is not None else None,
            margin_y=float(marg_y) if marg_y is not None else None,
            cycle=resolved_cycle,
            color_norm=resolved_norm,
            hatch=_normalize_hatch(hatch),
            grid_minor_x=gmx,
            grid_minor_y=gmy,
            tick_rotation_y=float(rot_y) if rot_y is not None else None,
            x_tick_loc=rust_x_tick_loc,
            y_tick_loc=rust_y_tick_loc,
            xtick_loc=rust_xtick_loc,
            ytick_loc=rust_ytick_loc,
            xtick_label_loc=rust_xtick_label_loc,
            ytick_label_loc=rust_ytick_label_loc,
            tick_dir_x=eff_xtickdir,
            tick_dir_y=eff_ytickdir,
            x_bounds=eff_xbounds,
            y_bounds=eff_ybounds,
            inbounds=bool(inbounds) if inbounds is not None else None,
            x_spine_loc=rust_x_spine_loc,
            y_spine_loc=rust_y_spine_loc,
            xlabel_size=_coerce_unit_pt(
                xlabelsize if xlabelsize is not None else eff_labelsize
            ),
            ylabel_size=_coerce_unit_pt(
                ylabelsize if ylabelsize is not None else eff_labelsize
            ),
            xlabel_color=xlabelcolor if xlabelcolor is not None else labelcolor,
            ylabel_color=ylabelcolor if ylabelcolor is not None else labelcolor,
            xlabel_rotation=(
                _coerce_mpl_rotation_to_svg_deg(
                    xlabelrotation
                    if xlabelrotation is not None
                    else extra_format_kwargs.get("xlabel_rotation")
                )
                if (
                    xlabelrotation is not None
                    or extra_format_kwargs.get("xlabel_rotation") is not None
                )
                else None
            ),
            ylabel_rotation=(
                _coerce_mpl_rotation_to_svg_deg(
                    ylabelrotation
                    if ylabelrotation is not None
                    else extra_format_kwargs.get("ylabel_rotation")
                )
                if (
                    ylabelrotation is not None
                    or extra_format_kwargs.get("ylabel_rotation") is not None
                )
                else None
            ),
            tick_label_size_x=_coerce_unit_pt(
                xticklabelsize if xticklabelsize is not None else eff_ticklabelsize
            ),
            tick_label_size_y=_coerce_unit_pt(
                yticklabelsize if yticklabelsize is not None else eff_ticklabelsize
            ),
            abc=eff_abc,
            abcloc=abcloc,
            x_locator=eff_x_locator,
            y_locator=eff_y_locator,
            x_formatter=eff_x_formatter,
            y_formatter=eff_y_formatter,
            x_color=xcolor if xcolor is not None else color,
            y_color=ycolor if ycolor is not None else color,
            xtick_len_pt=eff_xticklen,
            ytick_len_pt=eff_yticklen,
            xtick_minor_len_pt=eff_xtickminorlen,
            ytick_minor_len_pt=eff_ytickminorlen,
            xtick_width_pt=eff_xtickwidth,
            ytick_width_pt=eff_ytickwidth,
            title_pad_pt=_coerce_unit_pt(titlepad),
            title_above=bool(titleabove) if titleabove is not None else None,
            title_border=bool(titleborder) if titleborder is not None else None,
            title_bbox=bool(titlebbox) if titlebbox is not None else None,
            abc_border=bool(abcborder) if abcborder is not None else None,
            abc_bbox=bool(abcbbox) if abcbbox is not None else None,
            grid_linestyle=str(eff_grid_ls) if eff_grid_ls is not None else None,
            grid_linewidth=float(eff_grid_lw) if eff_grid_lw is not None else None,
            grid_alpha=float(eff_grid_alpha) if eff_grid_alpha is not None else None,
            grid_color_x=eff_grid_color,
            grid_color_y=eff_grid_color,
            title_weight=str(eff_title_weight)
            if eff_title_weight is not None
            else None,
            title_color=eff_title_color,
            label_pad_x=eff_label_pad_x,
            label_pad_y=eff_label_pad_y,
            abc_size=eff_abc_size,
            abc_color=eff_abc_color,
            spine_linewidth=eff_spine_lw,
        )
        self._handle.format_axes(self._id, **_fmt_call_kw)

        if pending_spine_offsets:
            for _oside, _afrac, _opt in pending_spine_offsets:
                self._handle.set_spine_offset(
                    self._id,
                    _oside,
                    axes_frac=_afrac,
                    outward_pt=_opt,
                )

        if (eff_xlim is not None or eff_ylim is not None) and self._data_insets:
            self._update_data_insets()
        if self._datashade_layers and (
            eff_xlim is not None
            or eff_ylim is not None
            or _fmt_call_kw.get("xscale") is not None
            or _fmt_call_kw.get("yscale") is not None
        ):
            self._refresh_datashade_layers()

        if any(
            t is not None
            for t in (
                eff_ltitle,
                eff_rtitle,
                eff_ultitle,
                eff_uctitle,
                eff_urtitle,
                eff_lltitle,
                eff_lctitle,
                eff_lrtitle,
            )
        ):
            self._handle.set_axes_extra_titles(
                self._id,
                ltitle=eff_ltitle,
                rtitle=eff_rtitle,
                ultitle=eff_ultitle,
                uctitle=eff_uctitle,
                urtitle=eff_urtitle,
                lltitle=eff_lltitle,
                lctitle=eff_lctitle,
                lrtitle=eff_lrtitle,
            )
        return self

    def set_title(
        self,
        label: str,
        loc: str | None = None,
        align: str | None = None,
        *,
        fontweight: str | None = None,
        weight: str | None = None,
        color: str | None = None,
        fontsize: float | str | None = None,
        size: float | str | None = None,
        pad: float | str | None = None,
        **kwargs: Any,
    ) -> Axes:
        self._format_meta["title"] = str(label)
        eff_wt = fontweight if fontweight is not None else weight
        eff_fs = fontsize if fontsize is not None else size
        if eff_fs is not None:
            fs_pt = _coerce_fontsize_pt(eff_fs)
            if fs_pt is not None:
                self._handle.set_theme_override({"title_size": fs_pt})
        fmt_kw: dict[str, Any] = {
            "title": label,
            "title_align": align or loc,
        }
        if eff_wt is not None:
            fmt_kw["title_weight"] = str(eff_wt)
        if color is not None:
            fmt_kw["title_color"] = _coerce_single_color(color) or str(color)
        if pad is not None:
            fmt_kw["title_pad_pt"] = _coerce_unit_pt(pad)
        self._handle.format_axes(self._id, **fmt_kw)
        return self

    def get_title(self, loc: str | None = None) -> str:
        if loc is not None:
            lk = str(loc).strip().lower()
            if lk in ("l", "left"):
                return str(self._format_meta.get("ltitle", ""))
            if lk in ("r", "right"):
                return str(self._format_meta.get("rtitle", ""))
        return str(self._format_meta.get("title", ""))

    def set_xlabel(
        self,
        xlabel: str,
        *,
        visible: bool | None = None,
        x: float | None = None,
        fontsize: float | str | None = None,
        size: float | str | None = None,
        color: str | None = None,
        rotation: float | str | None = None,
        **kwargs: Any,
    ) -> Axes:
        self._format_meta["xlabel"] = str(xlabel)
        if visible is not None:
            self._xlabel_visible = bool(visible)
        fmt_kw: dict[str, Any] = {"xlabel": xlabel}
        if x is not None:
            fmt_kw["xlabel_pos"] = float(x)
        eff_fs = fontsize if fontsize is not None else size
        if eff_fs is not None:
            fmt_kw["xlabel_size"] = _coerce_fontsize_pt(eff_fs)
        if color is not None:
            fmt_kw["xlabel_color"] = _coerce_single_color(color) or str(color)
        if rotation is not None:
            fmt_kw["xlabel_rotation"] = _coerce_mpl_rotation_to_svg_deg(rotation)
        if kwargs.get("labelpad") is not None:
            fmt_kw["label_pad_x"] = _coerce_unit_pt(kwargs["labelpad"])
        self._handle.format_axes(self._id, **fmt_kw)
        return self

    def get_xlabel(self) -> str:
        return str(self._format_meta.get("xlabel", ""))

    def set_ylabel(
        self,
        ylabel: str,
        *,
        visible: bool | None = None,
        y: float | None = None,
        fontsize: float | str | None = None,
        size: float | str | None = None,
        color: str | None = None,
        rotation: float | str | None = None,
        **kwargs: Any,
    ) -> Axes:
        self._format_meta["ylabel"] = str(ylabel)
        if visible is not None:
            self._ylabel_visible = bool(visible)
        fmt_kw: dict[str, Any] = {"ylabel": ylabel}
        if y is not None:
            fmt_kw["ylabel_pos"] = float(y)
        eff_fs = fontsize if fontsize is not None else size
        if eff_fs is not None:
            fmt_kw["ylabel_size"] = _coerce_fontsize_pt(eff_fs)
        if color is not None:
            fmt_kw["ylabel_color"] = _coerce_single_color(color) or str(color)
        if rotation is not None:
            fmt_kw["ylabel_rotation"] = _coerce_mpl_rotation_to_svg_deg(rotation)
        if kwargs.get("labelpad") is not None:
            fmt_kw["label_pad_y"] = _coerce_unit_pt(kwargs["labelpad"])
        self._handle.format_axes(self._id, **fmt_kw)
        return self

    def get_ylabel(self) -> str:
        return str(self._format_meta.get("ylabel", ""))

    def set_zlabel(self, zlabel: str) -> Axes:
        self._format_meta["zlabel"] = str(zlabel)
        self._handle.format_axes(self._id, zlabel=zlabel)
        return self

    def _project_ternary(self, t: Any, l: Any, r: Any) -> tuple[np.ndarray, np.ndarray]:
        """Project barycentric `(t, l, r)` simplex coordinates onto 2D equilateral triangle `(x, y)`."""
        from .ternary import barycentric_to_cartesian

        scale = float(self._ternary_cfg.get("scale", 1.0))
        return barycentric_to_cartesian(t, l, r, scale=scale)

    def set_tlabel(
        self, label: str, *, color: str | None = None, fontsize: float = 9.5
    ) -> Axes:
        """Set the top-vertex label on a ternary axes (`proj='ternary'`)."""
        from .ternary import set_ternary_label

        self._format_meta["tlabel"] = str(label)
        set_ternary_label(self, "t", label, color=color, fontsize=fontsize)
        return self

    def set_llabel(
        self, label: str, *, color: str | None = None, fontsize: float = 9.5
    ) -> Axes:
        """Set the bottom-left vertex label on a ternary axes (`proj='ternary'`)."""
        from .ternary import set_ternary_label

        self._format_meta["llabel"] = str(label)
        set_ternary_label(self, "l", label, color=color, fontsize=fontsize)
        return self

    def set_rlabel(
        self, label: str, *, color: str | None = None, fontsize: float = 9.5
    ) -> Axes:
        """Set the bottom-right vertex label on a ternary axes (`proj='ternary'`)."""
        from .ternary import set_ternary_label

        self._format_meta["rlabel"] = str(label)
        set_ternary_label(self, "r", label, color=color, fontsize=fontsize)
        return self

    def _live_axes_inversion(self) -> tuple[bool, bool]:
        try:
            inv_x, inv_y = self._handle.axes_inversion(self._id)
            return (bool(inv_x), bool(inv_y))
        except Exception:
            return (bool(self._invert_x), bool(self._invert_y))

    def set_xlim(
        self,
        left: Any = None,
        right: Any = None,
        *,
        emit: bool = True,
        auto: bool | None = None,
        xmin: Any = None,
        xmax: Any = None,
    ) -> Axes:
        if left is None and xmin is not None:
            left = xmin
        if right is None and xmax is not None:
            right = xmax
        if left is None and right is None:
            return self
        if right is None and isinstance(left, (tuple, list, np.ndarray)):
            raw_lo, raw_hi = left[0], left[1]
        else:
            raw_lo, raw_hi = left, right
        if raw_lo is None and raw_hi is None:
            return self
        has_dt = _mp_data.is_datetime_scalar(raw_lo) or _mp_data.is_datetime_scalar(
            raw_hi
        )
        if raw_lo is None or raw_hi is None:
            cur_lo, cur_hi = self.get_xlim()
            lo = _mp_data.coerce_coord_scalar(raw_lo) if raw_lo is not None else cur_lo
            hi = _mp_data.coerce_coord_scalar(raw_hi) if raw_hi is not None else cur_hi
        else:
            lo = _mp_data.coerce_coord_scalar(raw_lo)
            hi = _mp_data.coerce_coord_scalar(raw_hi)
        fmt_kw: dict[str, Any] = {}
        if has_dt:
            self._is_datetime_x = True
            fmt_kw["xscale"] = "datetime"
        if math.isfinite(lo) and math.isfinite(hi) and lo > hi:
            ordered = (hi, lo)
            self._invert_x = True
            self._auto_inverted_x = True
            fmt_kw["xlim"] = ordered
            fmt_kw["invert_x"] = True
            self._format_meta["xlim"] = ordered
        else:
            ordered = (lo, hi)
            fmt_kw["xlim"] = ordered
            if math.isfinite(lo) and math.isfinite(hi) and lo < hi:
                self._invert_x = False
                self._auto_inverted_x = False
                self._user_invert_x = False
                fmt_kw["invert_x"] = False
            self._format_meta["xlim"] = ordered
        self._user_xlim = True
        self._handle.format_axes(self._id, **fmt_kw)
        if self._data_insets:
            self._update_data_insets()
        if self._datashade_layers:
            self._refresh_datashade_layers()
        return self

    def get_xlim(self) -> tuple[float, float]:
        inv_x, _ = self._live_axes_inversion()
        if "xlim" in self._format_meta:
            lo, hi = self._format_meta["xlim"]
            lo_f, hi_f = float(lo), float(hi)
            return (hi_f, lo_f) if (inv_x and lo_f < hi_f) else (lo_f, hi_f)
        try:
            layout = json.loads(self._handle.layout_json())
            ax_lay = _find_axes_layout_entry(layout, self._id)
            if ax_lay is not None and "x_bounds" in ax_lay:
                bx = ax_lay["x_bounds"]
                lo_f, hi_f = float(bx[0]), float(bx[1])
                return (hi_f, lo_f) if (inv_x and lo_f < hi_f) else (lo_f, hi_f)
        except Exception:
            pass
        return (1.0, 0.0) if inv_x else (0.0, 1.0)

    def set_ylim(
        self,
        bottom: Any = None,
        top: Any = None,
        *,
        emit: bool = True,
        auto: bool | None = None,
        ymin: Any = None,
        ymax: Any = None,
    ) -> Axes:
        if bottom is None and ymin is not None:
            bottom = ymin
        if top is None and ymax is not None:
            top = ymax
        if bottom is None and top is None:
            return self
        if top is None and isinstance(bottom, (tuple, list, np.ndarray)):
            raw_lo, raw_hi = bottom[0], bottom[1]
        else:
            raw_lo, raw_hi = bottom, top
        if raw_lo is None and raw_hi is None:
            return self
        has_dt = _mp_data.is_datetime_scalar(raw_lo) or _mp_data.is_datetime_scalar(
            raw_hi
        )
        if raw_lo is None or raw_hi is None:
            cur_lo, cur_hi = self.get_ylim()
            lo = _mp_data.coerce_coord_scalar(raw_lo) if raw_lo is not None else cur_lo
            hi = _mp_data.coerce_coord_scalar(raw_hi) if raw_hi is not None else cur_hi
        else:
            lo = _mp_data.coerce_coord_scalar(raw_lo)
            hi = _mp_data.coerce_coord_scalar(raw_hi)
        fmt_kw: dict[str, Any] = {}
        if has_dt:
            self._is_datetime_y = True
            fmt_kw["yscale"] = "datetime"
        if math.isfinite(lo) and math.isfinite(hi) and lo > hi:
            ordered = (hi, lo)
            self._invert_y = True
            self._auto_inverted_y = True
            fmt_kw["ylim"] = ordered
            fmt_kw["invert_y"] = True
            self._format_meta["ylim"] = ordered
        else:
            ordered = (lo, hi)
            fmt_kw["ylim"] = ordered
            if math.isfinite(lo) and math.isfinite(hi) and lo < hi:
                self._invert_y = False
                self._auto_inverted_y = False
                self._user_invert_y = False
                fmt_kw["invert_y"] = False
            self._format_meta["ylim"] = ordered
        self._user_ylim = True
        self._handle.format_axes(self._id, **fmt_kw)
        if self._data_insets:
            self._update_data_insets()
        if self._datashade_layers:
            self._refresh_datashade_layers()
        return self

    def get_ylim(self) -> tuple[float, float]:
        _, inv_y = self._live_axes_inversion()
        if "ylim" in self._format_meta:
            lo, hi = self._format_meta["ylim"]
            lo_f, hi_f = float(lo), float(hi)
            return (hi_f, lo_f) if (inv_y and lo_f < hi_f) else (lo_f, hi_f)
        try:
            layout = json.loads(self._handle.layout_json())
            ax_lay = _find_axes_layout_entry(layout, self._id)
            if ax_lay is not None and "y_bounds" in ax_lay:
                by = ax_lay["y_bounds"]
                lo_f, hi_f = float(by[0]), float(by[1])
                return (hi_f, lo_f) if (inv_y and lo_f < hi_f) else (lo_f, hi_f)
        except Exception:
            pass
        return (1.0, 0.0) if inv_y else (0.0, 1.0)

    def get_xticks(self, *, minor: bool = False) -> np.ndarray:
        if not minor and "xticks" in self._format_meta:
            return np.asarray(self._format_meta["xticks"], dtype=np.float64)
        try:
            layout = json.loads(self._handle.layout_json())
            ax_lay = _find_axes_layout_entry(layout, self._id)
            if ax_lay is not None:
                key = "minor" if minor else "major"
                ticks = ((ax_lay.get("x_ticks") or {}).get(key)) or []
                return np.asarray([float(t["value"]) for t in ticks], dtype=np.float64)
        except Exception:
            pass
        return np.asarray([], dtype=np.float64)

    def get_yticks(self, *, minor: bool = False) -> np.ndarray:
        if not minor and "yticks" in self._format_meta:
            return np.asarray(self._format_meta["yticks"], dtype=np.float64)
        try:
            layout = json.loads(self._handle.layout_json())
            ax_lay = _find_axes_layout_entry(layout, self._id)
            if ax_lay is not None:
                key = "minor" if minor else "major"
                ticks = ((ax_lay.get("y_ticks") or {}).get(key)) or []
                return np.asarray([float(t["value"]) for t in ticks], dtype=np.float64)
        except Exception:
            pass
        return np.asarray([], dtype=np.float64)

    def get_xticklabels(self, *, minor: bool = False) -> list[_TickLabelProxy]:
        vis = self._format_meta.get("xticklabelloc") not in (False, "none", "neither")
        if not minor and "xticklabels" in self._format_meta:
            return [
                _TickLabelProxy(str(s), visible=vis, ax=self, axis="x")
                for s in self._format_meta["xticklabels"]
            ]
        try:
            layout = json.loads(self._handle.layout_json())
            ax_lay = _find_axes_layout_entry(layout, self._id)
            if ax_lay is not None:
                key = "minor" if minor else "major"
                ticks = ((ax_lay.get("x_ticks") or {}).get(key)) or []
                return [
                    _TickLabelProxy(
                        str(t.get("label", "")), visible=vis, ax=self, axis="x"
                    )
                    for t in ticks
                ]
        except Exception:
            pass
        return []

    def get_yticklabels(self, *, minor: bool = False) -> list[_TickLabelProxy]:
        vis = self._format_meta.get("yticklabelloc") not in (False, "none", "neither")
        if not minor and "yticklabels" in self._format_meta:
            return [
                _TickLabelProxy(str(s), visible=vis, ax=self, axis="y")
                for s in self._format_meta["yticklabels"]
            ]
        try:
            layout = json.loads(self._handle.layout_json())
            ax_lay = _find_axes_layout_entry(layout, self._id)
            if ax_lay is not None:
                key = "minor" if minor else "major"
                ticks = ((ax_lay.get("y_ticks") or {}).get(key)) or []
                return [
                    _TickLabelProxy(
                        str(t.get("label", "")), visible=vis, ax=self, axis="y"
                    )
                    for t in ticks
                ]
        except Exception:
            pass
        return []

    def set_zlim(self, bottom: Any = None, top: float | None = None) -> Axes:
        if top is None and isinstance(bottom, (tuple, list, np.ndarray)):
            lo, hi = float(bottom[0]), float(bottom[1])
        else:
            lo, hi = float(bottom), float(top)  # type: ignore[arg-type]
        self._handle.format_axes(self._id, zlim=(lo, hi))
        return self

    def set_xscale(self, value: Any, **kwargs: Any) -> Axes:
        unwrapped = _unwrap_plotato_spec(value)
        spec: Any = (
            {"kind": unwrapped, **kwargs}
            if (kwargs and isinstance(unwrapped, str))
            else unwrapped
        )
        self._handle.format_axes(self._id, xscale=spec)
        if self._datashade_layers:
            self._refresh_datashade_layers()
        return self

    def set_yscale(self, value: Any, **kwargs: Any) -> Axes:
        unwrapped = _unwrap_plotato_spec(value)
        spec: Any = (
            {"kind": unwrapped, **kwargs}
            if (kwargs and isinstance(unwrapped, str))
            else unwrapped
        )
        self._handle.format_axes(self._id, yscale=spec)
        if self._datashade_layers:
            self._refresh_datashade_layers()
        return self

    def set_zscale(self, value: Any, **kwargs: Any) -> Axes:
        unwrapped = _unwrap_plotato_spec(value)
        spec: Any = (
            {"kind": unwrapped, **kwargs}
            if (kwargs and isinstance(unwrapped, str))
            else unwrapped
        )
        self._handle.format_axes(self._id, zscale=spec)
        return self

    def grid(
        self,
        visible: bool | None = None,
        which: str = "major",
        axis: str = "both",
        **kwargs: Any,
    ) -> Axes:
        flag = True if visible is None else bool(visible)
        ax_norm = str(axis).strip().lower()
        which_norm = str(which).strip().lower()
        gx: bool | None = None
        gy: bool | None = None
        gmx: bool | None = None
        gmy: bool | None = None
        if which_norm in ("major", "both"):
            gx = flag if ax_norm in ("both", "x") else None
            gy = flag if ax_norm in ("both", "y") else None
        if which_norm in ("minor", "both"):
            gmx = flag if ax_norm in ("both", "x") else None
            gmy = flag if ax_norm in ("both", "y") else None

        raw_ls = kwargs.get("linestyle", kwargs.get("ls"))
        raw_lw = kwargs.get("linewidth", kwargs.get("lw"))
        raw_alpha = kwargs.get("alpha")
        raw_color = kwargs.get("color", kwargs.get("c"))
        ls_str = str(raw_ls) if raw_ls is not None else None
        lw_val = float(raw_lw) if raw_lw is not None else None
        alpha_val = float(raw_alpha) if raw_alpha is not None else None
        col_str = (
            (_coerce_single_color(raw_color) or str(raw_color))
            if raw_color is not None
            else None
        )

        fmt_kw: dict[str, Any] = {
            "grid_x": gx,
            "grid_y": gy,
            "grid_minor_x": gmx,
            "grid_minor_y": gmy,
        }
        if ax_norm in ("both", "x"):
            if ls_str is not None:
                fmt_kw["grid_linestyle_x"] = ls_str
            if lw_val is not None:
                fmt_kw["grid_linewidth_x"] = lw_val
            if alpha_val is not None:
                fmt_kw["grid_alpha_x"] = alpha_val
            if col_str is not None:
                fmt_kw["grid_color_x"] = col_str
        if ax_norm in ("both", "y"):
            if ls_str is not None:
                fmt_kw["grid_linestyle_y"] = ls_str
            if lw_val is not None:
                fmt_kw["grid_linewidth_y"] = lw_val
            if alpha_val is not None:
                fmt_kw["grid_alpha_y"] = alpha_val
            if col_str is not None:
                fmt_kw["grid_color_y"] = col_str

        self._handle.format_axes(self._id, **fmt_kw)
        return self

    def invert_xaxis(self) -> Axes:
        cur_x, _ = self._live_axes_inversion()
        self._invert_x = not cur_x
        self._user_invert_x = True
        self._auto_inverted_x = False
        self._handle.format_axes(self._id, invert_x=self._invert_x)
        return self

    def invert_yaxis(self) -> Axes:
        _, cur_y = self._live_axes_inversion()
        self._invert_y = not cur_y
        self._user_invert_y = True
        self._auto_inverted_y = False
        self._handle.format_axes(self._id, invert_y=self._invert_y)
        return self

    def xaxis_inverted(self) -> bool:
        return self._live_axes_inversion()[0]

    def yaxis_inverted(self) -> bool:
        return self._live_axes_inversion()[1]

    def set_aspect(
        self,
        aspect: Any,
        adjustable: str | None = None,
        anchor: str | None = None,
        share: bool = False,
    ) -> Axes:
        if anchor is not None:
            self.set_anchor(anchor, share=share)
        self._handle.format_axes(self._id, aspect=aspect)
        return self

    def set_box_aspect(self, aspect: float | None = None) -> Axes:
        """Set the physical box aspect ratio (height / width) of the axes."""
        self._box_aspect = None if aspect is None else float(aspect)
        self._handle.format_axes(
            self._id,
            aspect="auto" if aspect is None else float(aspect),
        )
        return self

    def set_anchor(
        self, anchor: str | tuple[float, float], share: bool = False
    ) -> Axes:
        """Set the Matplotlib-compatible anchor position for an axes box."""
        self._anchor = anchor
        return self

    def get_anchor(self) -> str | tuple[float, float]:
        """Return the configured anchor position (defaults to ``'C'``)."""
        return getattr(self, "_anchor", "C")

    def set_axis_off(self) -> Axes:
        """Turn off axis spines, ticks, tick labels, and grid."""
        self._axis_on = False
        self.format(
            spines="none",
            xticks=[],
            yticks=[],
            grid=False,
            gridminor=False,
        )
        return self

    def set_axis_on(self) -> Axes:
        """Turn axis spines back on."""
        self._axis_on = True
        self.format(spines=["top", "right", "bottom", "left"])
        return self

    def axis(self, arg: Any = None, **kwargs: Any) -> Any:
        """Matplotlib-compatible ``ax.axis('off'|'on'|'equal'|'scaled'|'auto'|[xmin, xmax, ymin, ymax])``."""
        if isinstance(arg, str):
            low = arg.strip().lower()
            if low == "off":
                self.set_axis_off()
                return self.get_xlim() + self.get_ylim()
            if low == "on":
                self.set_axis_on()
                return self.get_xlim() + self.get_ylim()
            if low in ("equal", "scaled"):
                self.set_aspect("equal")
                return self.get_xlim() + self.get_ylim()
            if low in ("auto", "normal"):
                self.set_aspect("auto")
                return self.get_xlim() + self.get_ylim()
            if low == "tight":
                self.margins(0.0)
                return self.get_xlim() + self.get_ylim()
        elif isinstance(arg, (list, tuple)) and len(arg) == 4:
            self.set_xlim(float(arg[0]), float(arg[1]))
            self.set_ylim(float(arg[2]), float(arg[3]))
        return self.get_xlim() + self.get_ylim()

    def set_xticks(self, ticks: Any, labels: Sequence[str] | None = None) -> Axes:
        self._handle.format_axes(
            self._id,
            xticks=ticks,
            xticklabels=list(labels) if labels is not None else None,
        )
        return self

    def set_yticks(self, ticks: Any, labels: Sequence[str] | None = None) -> Axes:
        self._handle.format_axes(
            self._id,
            yticks=ticks,
            yticklabels=list(labels) if labels is not None else None,
        )
        return self

    def set_xticklabels(
        self, labels: Sequence[Any], *, rotation: Any = None, **kwargs: Any
    ) -> list[_TextProxy]:
        str_labels = [str(s) for s in labels]
        self._format_meta["xticklabels"] = str_labels
        rot_val = (
            (
                90.0
                if str(rotation).lower() == "vertical"
                else (0.0 if str(rotation).lower() == "horizontal" else float(rotation))
            )
            if rotation is not None
            else None
        )
        fs_raw = kwargs.get("fontsize", kwargs.get("size"))
        fs_pt = _coerce_fontsize_pt(fs_raw) if fs_raw is not None else None
        col = kwargs.get("color")
        fw = kwargs.get("fontweight", kwargs.get("weight"))
        fmt_kw: dict[str, Any] = {
            "xticklabels": str_labels,
            "tick_rotation_x": rot_val,
        }
        if fw is not None:
            self._format_meta["xticklabelweight"] = str(fw)
            fmt_kw["tick_label_weight_x"] = str(fw)
        if fs_pt is not None:
            fmt_kw["tick_label_size_x"] = fs_pt
            self._format_meta["xticklabelsize"] = fs_pt
        if col is not None:
            col_str = _coerce_single_color(col) or str(col)
            fmt_kw["tick_label_color_x"] = col_str
            self._format_meta["xticklabelcolor"] = col_str
        self._handle.format_axes(self._id, **fmt_kw)
        proxies = [_TextProxy(s) for s in str_labels]
        for p in proxies:
            if rot_val is not None:
                p.set_rotation(rot_val)
            if fs_pt is not None:
                p.set_fontsize(fs_pt)
            if col is not None:
                p.set_color(col)
            if fw is not None:
                p.set_fontweight(fw)
        return proxies

    def set_yticklabels(
        self, labels: Sequence[Any], *, rotation: Any = None, **kwargs: Any
    ) -> list[_TextProxy]:
        str_labels = [str(s) for s in labels]
        self._format_meta["yticklabels"] = str_labels
        rot_val = (
            (
                90.0
                if str(rotation).lower() == "vertical"
                else (0.0 if str(rotation).lower() == "horizontal" else float(rotation))
            )
            if rotation is not None
            else None
        )
        fs_raw = kwargs.get("fontsize", kwargs.get("size"))
        fs_pt = _coerce_fontsize_pt(fs_raw) if fs_raw is not None else None
        col = kwargs.get("color")
        fw = kwargs.get("fontweight", kwargs.get("weight"))
        fmt_kw: dict[str, Any] = {
            "yticklabels": str_labels,
            "tick_rotation_y": rot_val,
        }
        if fw is not None:
            self._format_meta["yticklabelweight"] = str(fw)
            fmt_kw["tick_label_weight_y"] = str(fw)
        if fs_pt is not None:
            fmt_kw["tick_label_size_y"] = fs_pt
            self._format_meta["yticklabelsize"] = fs_pt
        if col is not None:
            col_str = _coerce_single_color(col) or str(col)
            fmt_kw["tick_label_color_y"] = col_str
            self._format_meta["yticklabelcolor"] = col_str
        self._handle.format_axes(self._id, **fmt_kw)
        proxies = [_TextProxy(s) for s in str_labels]
        for p in proxies:
            if rot_val is not None:
                p.set_rotation(rot_val)
            if fs_pt is not None:
                p.set_fontsize(fs_pt)
            if col is not None:
                p.set_color(col)
            if fw is not None:
                p.set_fontweight(fw)
        return proxies

    def set_facecolor(self, color: str) -> Axes:
        self._handle.format_axes(self._id, facecolor=color)
        return self

    def margins(
        self,
        *margins: float,
        x: float | None = None,
        y: float | None = None,
        tight: bool | None = True,
    ) -> Axes | tuple[float, float]:
        if not margins and x is None and y is None:
            return (
                float(self._format_meta.get("xmargin", 0.05)),
                float(self._format_meta.get("ymargin", 0.05)),
            )
        if len(margins) == 1:
            x = y = float(margins[0])
        elif len(margins) >= 2:
            x, y = float(margins[0]), float(margins[1])
        if x is not None:
            self._format_meta["xmargin"] = float(x)
        if y is not None:
            self._format_meta["ymargin"] = float(y)
        self._handle.format_axes(
            self._id,
            margin_x=float(x) if x is not None else None,
            margin_y=float(y) if y is not None else None,
        )
        return self

    def tick_params(
        self,
        axis: str = "both",
        which: str = "major",
        **kwargs: Any,
    ) -> Axes:
        """Configure ticks and tick labels (Matplotlib `tick_params` translated to `self.format(...)`)."""
        ax_norm = str(axis).strip().lower()
        if ax_norm not in ("both", "x", "y"):
            raise ValueError(
                f"tick_params axis must be 'both', 'x', or 'y', got {axis!r}"
            )
        which_norm = str(which).strip().lower()
        if which_norm not in ("major", "minor", "both"):
            raise ValueError(
                f"tick_params which must be 'major', 'minor', or 'both', got {which!r}"
            )

        self._tick_params_meta[(ax_norm, which_norm)] = dict(kwargs)
        fmt_kw: dict[str, Any] = {}

        tlen = kwargs.get("length")
        tlen_f = float(tlen) if tlen is not None else None

        if which_norm == "minor":
            if tlen_f is not None and tlen_f == 0.0:
                if ax_norm in ("both", "x"):
                    fmt_kw["xtickminor"] = False
                    fmt_kw["xtickminorlen"] = 0.0
                if ax_norm in ("both", "y"):
                    fmt_kw["ytickminor"] = False
                    fmt_kw["ytickminorlen"] = 0.0
            else:
                if ax_norm in ("both", "x"):
                    fmt_kw["xtickminor"] = True
                    if tlen_f is not None:
                        fmt_kw["xtickminorlen"] = tlen_f
                if ax_norm in ("both", "y"):
                    fmt_kw["ytickminor"] = True
                    if tlen_f is not None:
                        fmt_kw["ytickminorlen"] = tlen_f
        elif which_norm == "major":
            if tlen_f is not None:
                if ax_norm == "both":
                    fmt_kw["ticklen"] = tlen_f
                elif ax_norm == "x":
                    fmt_kw["xticklen"] = tlen_f
                else:
                    fmt_kw["yticklen"] = tlen_f
        else:  # which_norm == "both"
            enable_minor = tlen_f is None or tlen_f > 0.0
            if ax_norm in ("both", "x"):
                fmt_kw["xtickminor"] = enable_minor
                if tlen_f is not None:
                    fmt_kw["xticklen"] = tlen_f
                    fmt_kw["xtickminorlen"] = tlen_f
            if ax_norm in ("both", "y"):
                fmt_kw["ytickminor"] = enable_minor
                if tlen_f is not None:
                    fmt_kw["yticklen"] = tlen_f
                    fmt_kw["ytickminorlen"] = tlen_f

        direction = kwargs.get("direction")
        if direction is not None:
            if ax_norm == "both":
                fmt_kw["tickdir"] = str(direction)
            elif ax_norm == "x":
                fmt_kw["xtickdir"] = str(direction)
            else:
                fmt_kw["ytickdir"] = str(direction)

        rust_color_kw: dict[str, Any] = {}
        color = kwargs.get("color", kwargs.get("colors"))
        if color is not None:
            c_str = _coerce_single_color(color) or str(color)
            if which_norm in ("major", "both"):
                if ax_norm in ("both", "x"):
                    rust_color_kw["tick_color_x"] = c_str
                    self._format_meta["xtickcolor"] = c_str
                if ax_norm in ("both", "y"):
                    rust_color_kw["tick_color_y"] = c_str
                    self._format_meta["ytickcolor"] = c_str
            if which_norm in ("minor", "both"):
                if ax_norm in ("both", "x"):
                    rust_color_kw["tick_minor_color_x"] = c_str
                    self._format_meta["xtickminorcolor"] = c_str
                if ax_norm in ("both", "y"):
                    rust_color_kw["tick_minor_color_y"] = c_str
                    self._format_meta["ytickminorcolor"] = c_str

        labelsize = kwargs.get("labelsize")
        if labelsize is not None and which_norm in ("major", "both"):
            if ax_norm == "both":
                fmt_kw["ticklabelsize"] = labelsize
            elif ax_norm == "x":
                fmt_kw["xticklabelsize"] = labelsize
            else:
                fmt_kw["yticklabelsize"] = labelsize

        labelcolor = kwargs.get("labelcolor", kwargs.get("colors"))
        if labelcolor is not None and which_norm in ("major", "both"):
            lc_str = _coerce_single_color(labelcolor) or str(labelcolor)
            if ax_norm in ("both", "x"):
                rust_color_kw["tick_label_color_x"] = lc_str
                self._format_meta["xticklabelcolor"] = lc_str
            if ax_norm in ("both", "y"):
                rust_color_kw["tick_label_color_y"] = lc_str
                self._format_meta["yticklabelcolor"] = lc_str

        rot = kwargs.get("labelrotation", kwargs.get("rotation"))
        if rot is not None:
            if ax_norm in ("both", "x"):
                fmt_kw["xrotation"] = float(rot)
            if ax_norm in ("both", "y"):
                fmt_kw["yrotation"] = float(rot)

        twidth = kwargs.get("width")
        if twidth is not None:
            if ax_norm == "both":
                fmt_kw["tickwidth"] = float(twidth)
            elif ax_norm == "x":
                fmt_kw["xtickwidth"] = float(twidth)
            else:
                fmt_kw["ytickwidth"] = float(twidth)

        def _sides_from_loc(raw: Any, default_side: str) -> set[str]:
            if raw is None:
                return {default_side}
            if raw is False:
                return set()
            if raw is True:
                return {default_side}
            s = str(raw).strip().lower()
            if s in ("neither", "none", "off", "false", ""):
                return set()
            if s in ("both", "all"):
                return (
                    {"top", "bottom"}
                    if default_side in ("top", "bottom")
                    else {"left", "right"}
                )
            if s in ("t", "top"):
                return {"top"}
            if s in ("b", "bottom"):
                return {"bottom"}
            if s in ("l", "left"):
                return {"left"}
            if s in ("r", "right"):
                return {"right"}
            return {default_side}

        def _loc_from_sides(sides: set[str], primary: str, secondary: str) -> str:
            if primary in sides and secondary in sides:
                return "both"
            if primary in sides:
                return primary
            if secondary in sides:
                return secondary
            return "neither"

        if ax_norm in ("both", "x"):
            top_v = kwargs.get("top")
            bot_v = kwargs.get("bottom")
            ltop_v = kwargs.get("labeltop")
            lbot_v = kwargs.get("labelbottom")
            if which_norm == "minor":
                if (bot_v is False and top_v is not True) or (
                    top_v is False and bot_v is False
                ):
                    fmt_kw["xtickminor"] = False
            else:
                if top_v is not None or bot_v is not None:
                    x_sides = _sides_from_loc(
                        self._format_meta.get("xtickloc"), "bottom"
                    )
                    if top_v is True:
                        x_sides.add("top")
                    elif top_v is False:
                        x_sides.discard("top")
                    if bot_v is True:
                        x_sides.add("bottom")
                    elif bot_v is False:
                        x_sides.discard("bottom")
                    fmt_kw["xtickloc"] = _loc_from_sides(x_sides, "bottom", "top")

                if ltop_v is not None or lbot_v is not None:
                    xl_sides = _sides_from_loc(
                        self._format_meta.get("xticklabelloc"), "bottom"
                    )
                    if ltop_v is True:
                        xl_sides.add("top")
                    elif ltop_v is False:
                        xl_sides.discard("top")
                    if lbot_v is True:
                        xl_sides.add("bottom")
                    elif lbot_v is False:
                        xl_sides.discard("bottom")
                    fmt_kw["xticklabelloc"] = _loc_from_sides(xl_sides, "bottom", "top")

        if ax_norm in ("both", "y"):
            left_v = kwargs.get("left")
            right_v = kwargs.get("right")
            lleft_v = kwargs.get("labelleft")
            lright_v = kwargs.get("labelright")
            if which_norm == "minor":
                if (left_v is False and right_v is not True) or (
                    left_v is False and right_v is False
                ):
                    fmt_kw["ytickminor"] = False
            else:
                if left_v is not None or right_v is not None:
                    y_sides = _sides_from_loc(self._format_meta.get("ytickloc"), "left")
                    if left_v is True:
                        y_sides.add("left")
                    elif left_v is False:
                        y_sides.discard("left")
                    if right_v is True:
                        y_sides.add("right")
                    elif right_v is False:
                        y_sides.discard("right")
                    fmt_kw["ytickloc"] = _loc_from_sides(y_sides, "left", "right")

                if lleft_v is not None or lright_v is not None:
                    yl_sides = _sides_from_loc(
                        self._format_meta.get("yticklabelloc"), "left"
                    )
                    if lleft_v is True:
                        yl_sides.add("left")
                    elif lleft_v is False:
                        yl_sides.discard("left")
                    if lright_v is True:
                        yl_sides.add("right")
                    elif lright_v is False:
                        yl_sides.discard("right")
                    fmt_kw["yticklabelloc"] = _loc_from_sides(yl_sides, "left", "right")

        if fmt_kw:
            self.format(**fmt_kw)
        if rust_color_kw:
            self._handle.format_axes(self._id, **rust_color_kw)
        return self

    # ------------------------------------------------------------------
    # Guides (Legend & Colorbar)
    # ------------------------------------------------------------------

    def legend(
        self,
        *args: Any,
        loc: LegendLoc | str | None = None,
        handles: Sequence[Any] | None = None,
        labels: Sequence[Any] | None = None,
        title: str | None = None,
        ncols: int | None = None,
        ncol: int | None = None,
        frame: bool | None = None,
        frameon: bool | None = None,
        fontsize: float | None = None,
        order: str | None = None,
        center: bool | None = None,
        alphabetize: bool | None = None,
        reverse: bool | None = None,
        facecolor: str | None = None,
        edgecolor: str | None = None,
        framealpha: float | None = None,
        frame_alpha: float | None = None,
        fancybox: bool | None = None,
        shadow: bool | None = None,
        align: str | None = None,
        queue: bool = False,
        lw: float | None = None,
        linewidth: float | None = None,
        columnspacing: float | str | None = None,
        handlelength: float | None = None,
        handleheight: float | None = None,
        handletextpad: float | None = None,
        borderpad: float | None = None,
        labelspacing: float | None = None,
        pad: float | str | None = None,
        bbox_to_anchor: tuple[float, float]
        | tuple[float, float, float, float]
        | None = None,
        handler_map: Mapping[Any, Any] | None = None,
        **extra_kwargs: Any,
    ) -> Axes:
        """Add an inset or outer axes-level legend.

        Parameters
        ----------
        loc : LegendLoc, optional
            Inset corner (``"best"``, ``"ur"``, ``"ul"``, ``"ll"``, ``"lr"``) or outer
            side (``"r"``, ``"l"``, ``"t"``, ``"b"``).
        handles : sequence, optional
            Explicit artist handles or ``LegendEntry`` objects (auto-collected if omitted).
        labels : sequence of str, optional
            Override legend entry labels.
        title : str, optional
            Optional legend header text.
        ncols : int, optional
            Number of legend columns.
        frame : bool, optional
            Show or hide the legend box frame.

        Returns
        -------
        Axes
            This axes for chaining.

        Example
        -------
        >>> fig, ax = plt.subplots(); ax.plot(x, y, label="Fit")
        >>> ax.legend(loc="ur", frame=False)
        """
        if len(args) == 1:
            if isinstance(args[0], str):
                if loc is None:
                    loc = args[0]
            elif isinstance(args[0], (_ArtistHandle, Mappable, Axes)):
                handles = [args[0]]
            elif (
                isinstance(args[0], (list, tuple))
                and len(args[0]) > 0
                and not all(isinstance(v, str) for v in args[0])
            ):
                handles = args[0]
            else:
                labels = args[0]
        elif len(args) == 2:
            handles, labels = args[0], args[1]
        elif len(args) > 2:
            raise TypeError(
                f"legend() expected at most 2 positional arguments, got {len(args)}"
            )

        eff_loc = loc if loc is not None else "ur"
        cols = ncols if ncols is not None else ncol
        if cols is None and str(eff_loc).strip().lower() in ("b", "bottom", "t", "top"):
            cols = 3
        eff_frameon = frameon if frameon is not None else frame
        eff_frame_alpha = frame_alpha if frame_alpha is not None else framealpha
        eff_fc = facecolor if facecolor is not None else extra_kwargs.pop("fc", None)
        eff_ec = edgecolor if edgecolor is not None else extra_kwargs.pop("ec", None)
        handle_kw = extra_kwargs.pop("handle_kw", None)

        # Validate spacing unit strings (e.g. "2em", "3pt"; invalid units like "15x" raise ValueError)
        for _sp_val in (
            columnspacing,
            handlelength,
            handleheight,
            handletextpad,
            borderpad,
            labelspacing,
            pad,
        ):
            if isinstance(_sp_val, str):
                _units(_sp_val, "pt")

        # When handles/labels are omitted, fall back to external Matplotlib/Seaborn proxy artists
        # added via add_artist() (not Plotato _ArtistHandles, which are already in Rust series/patches).
        if handles is None and labels is None and self._labeled_handles:
            ext_handles = [
                h for h in self._labeled_handles if not isinstance(h, _ArtistHandle)
            ]
            dedup_h: list[Any] = []
            dedup_l: list[str] = []
            seen_lbls: set[str] = set()
            for h in ext_handles:
                lbl = (
                    h.get_label()
                    if callable(getattr(h, "get_label", None))
                    else getattr(h, "label", None)
                )
                if (
                    isinstance(lbl, str)
                    and lbl
                    and not lbl.startswith("_")
                    and lbl not in seen_lbls
                ):
                    seen_lbls.add(lbl)
                    dedup_h.append(h)
                    dedup_l.append(lbl)
            if dedup_h:
                handles = dedup_h
                labels = dedup_l

        entries = _build_legend_entries(handles=handles, labels=labels)
        if entries is None and isinstance(handle_kw, Mapping) and handle_kw:
            # Materialize series entries from Rust spec so handle_kw overrides (e.g. marker='d') apply
            try:
                spec_doc = json.loads(self._handle.to_json())
                ax_d = self._find_ax_spec_in_doc(spec_doc, self._id)
                if ax_d is not None:
                    mat_entries: list[dict[str, Any]] = []
                    for ser in ax_d.get("series") or []:
                        if isinstance(ser, dict) and ser:
                            var_name, inner = next(iter(ser.items()))
                            if isinstance(inner, dict):
                                lbl = inner.get("label")
                                if (
                                    isinstance(lbl, str)
                                    and lbl
                                    and not lbl.startswith("_")
                                ):
                                    ent_d: dict[str, Any] = {
                                        "label": lbl,
                                        "kind": "line"
                                        if var_name == "Line"
                                        else "patch",
                                    }
                                    c_hex = _color_obj_to_hex(inner.get("color"))
                                    if c_hex is not None:
                                        ent_d["color"] = c_hex
                                    if inner.get("linewidth") is not None:
                                        ent_d["linewidth"] = float(inner["linewidth"])
                                    mat_entries.append(ent_d)
                    if mat_entries:
                        entries = mat_entries
            except Exception:
                pass
        if entries is not None and isinstance(handle_kw, Mapping) and handle_kw:
            hk_mk = handle_kw.get("marker", handle_kw.get("m"))
            hk_ms = handle_kw.get("markersize", handle_kw.get("ms"))
            hk_lw = handle_kw.get("linewidth", handle_kw.get("lw"))
            hk_ls = handle_kw.get("linestyle", handle_kw.get("ls"))
            hk_alpha = handle_kw.get("alpha")
            for ent_d in entries:
                if hk_mk is not None:
                    ent_d["marker"] = str(hk_mk)
                if hk_ms is not None:
                    ent_d["markersize"] = float(hk_ms)
                if hk_lw is not None:
                    ent_d["linewidth"] = float(hk_lw)
                if hk_ls is not None:
                    ent_d["linestyle"] = str(hk_ls)
                if hk_alpha is not None:
                    ent_d["alpha"] = float(hk_alpha)
        if entries is not None:
            for ent_d in entries:
                if "color" in ent_d:
                    c_norm = _coerce_handle_color(ent_d["color"])
                    if c_norm is not None:
                        ent_d["color"] = c_norm
                    else:
                        ent_d.pop("color", None)
                if "edgecolor" in ent_d:
                    ec_norm = _coerce_handle_color(ent_d["edgecolor"], allow_none=True)
                    if ec_norm is not None:
                        ent_d["edgecolor"] = ec_norm
                    else:
                        ent_d.pop("edgecolor", None)
                if "markerfacecolor" in ent_d:
                    mfc_norm = _coerce_handle_color(
                        ent_d["markerfacecolor"], allow_none=True
                    )
                    if mfc_norm is not None:
                        ent_d["markerfacecolor"] = mfc_norm
                    else:
                        ent_d.pop("markerfacecolor", None)
            self._last_legend_entries = entries

        eff_leg_fs = (
            float(fontsize)
            if fontsize is not None
            else float(rc.get("legend.fontsize", rc["font.size"]))
        )
        eff_colspacing = (
            float(_units(columnspacing, numeric="em", dest="pt", fontsize=eff_leg_fs))
            if columnspacing is not None
            else None
        )
        eff_pad = (
            float(_units(pad, numeric="em", dest="pt", fontsize=float(rc["font.size"])))
            if pad is not None
            else None
        )
        eff_bbox_anchor: tuple[float, float] | None = None
        eff_bbox_anchor_size: tuple[float, float] | None = None
        if bbox_to_anchor is not None:
            if isinstance(bbox_to_anchor, (tuple, list, np.ndarray)):
                arr_ba = list(bbox_to_anchor)
                if len(arr_ba) == 2:
                    eff_bbox_anchor = (float(arr_ba[0]), float(arr_ba[1]))
                elif len(arr_ba) == 4:
                    eff_bbox_anchor = (float(arr_ba[0]), float(arr_ba[1]))
                    eff_bbox_anchor_size = (float(arr_ba[2]), float(arr_ba[3]))
                else:
                    raise ValueError(
                        f"bbox_to_anchor must be a 2-tuple or 4-tuple, got length {len(arr_ba)}"
                    )
            else:
                raise TypeError(
                    f"bbox_to_anchor must be a 2-tuple or 4-tuple, got {type(bbox_to_anchor).__name__}"
                )

        leg_kw: dict[str, Any] = {
            "loc": eff_loc,
            "title": title,
            "ncols": cols,
            "frameon": bool(eff_frameon) if eff_frameon is not None else None,
            "fontsize": float(fontsize) if fontsize is not None else None,
            "entries": entries,
            "order": str(order) if order is not None else None,
            "center": bool(center) if center is not None else None,
            "alphabetize": bool(alphabetize) if alphabetize is not None else None,
            "reverse": bool(reverse) if reverse is not None else None,
            "facecolor": _coerce_single_color(eff_fc) if eff_fc is not None else None,
            "edgecolor": _coerce_single_color(eff_ec) if eff_ec is not None else None,
            "frame_alpha": float(eff_frame_alpha)
            if eff_frame_alpha is not None
            else None,
            "fancybox": bool(fancybox) if fancybox is not None else None,
            "shadow": bool(shadow) if shadow is not None else None,
            "align": str(align) if align is not None else None,
            "columnspacing": eff_colspacing,
            "pad": eff_pad,
            "bbox_to_anchor": eff_bbox_anchor,
            "bbox_to_anchor_size": eff_bbox_anchor_size,
        }

        target_key = ("axes", self._id, None, None, None, None)
        norm_loc = _normalize_guide_loc(eff_loc, "ur")
        # When replacing a legend at the exact same (axes_id, loc) without queue=True,
        # strip the stale Legend guide so repeated ax.plot(..., legend='ul') / ax.legend()
        # updates cleanly instead of stacking duplicate boxes.
        if not queue:
            try:
                self._handle.remove_axes_legend_at(self._id, norm_loc)
            except Exception:
                pass
        if self._figure is not None and hasattr(self._figure, "_handle_legend_queue"):
            self._figure._handle_legend_queue(
                target_key=target_key,
                norm_loc=norm_loc,
                queue=bool(queue),
                leg_kw=leg_kw,
                auto_axes_id=self._id,
            )
        else:
            self._handle.add_legend(
                target_kind="axes",
                axes_id=self._id,
                **leg_kw,
            )
        return self

    add_legend = legend

    def entrylegend(self, entries: Any, **kwargs: Any) -> Axes:
        """Add a legend constructed from explicit `LegendEntry` items."""
        from . import legends as _legends

        return _legends.entrylegend(self, entries, **kwargs)  # type: ignore[return-value]

    def catlegend(self, labels: Any, colors: Any = None, **kwargs: Any) -> Axes:
        """Add a categorical swatch legend."""
        from . import legends as _legends

        return _legends.catlegend(self, labels, colors=colors, **kwargs)  # type: ignore[return-value]

    def numlegend(self, values: Any = None, **kwargs: Any) -> Axes:
        """Add a numeric-level legend sampled from a colormap."""
        from . import legends as _legends

        return _legends.numlegend(self, values, **kwargs)  # type: ignore[return-value]

    def sizelegend(self, sizes: Any = None, **kwargs: Any) -> Axes:
        """Add a marker-size legend."""
        from . import legends as _legends

        return _legends.sizelegend(self, sizes, **kwargs)  # type: ignore[return-value]

    def geolegend(
        self, entries_or_labels: Any, colors: Any = None, **kwargs: Any
    ) -> Axes:
        """Add a geographic / choropleth patch legend with optional hatches."""
        from . import legends as _legends

        return _legends.geolegend(self, entries_or_labels, colors=colors, **kwargs)  # type: ignore[return-value]

    def colorbar(
        self,
        mappable: Mappable | str | Any | None = None,
        *,
        loc: str = "r",
        side: str | None = None,
        cmap: Any = None,
        cmap_kw: dict[str, Any] | None = None,
        vmin: float | None = None,
        vmax: float | None = None,
        label: str | None = None,
        labels: Sequence[str] | None = None,
        ticks: Any = None,
        ticklabels: Sequence[str] | None = None,
        width: float | str | None = None,
        pad: float | str | None = None,
        extend: str | None = None,
        length: float | str | None = None,
        shrink: float | str | None = None,
        drawedges: bool | None = None,
        reverse: bool | None = None,
        tickloc: str | None = None,
        ticklen: float | str | None = None,
        tickdir: str | None = None,
        minorticks: bool | None = None,
        tickminor: bool | None = None,
        linewidth: float | str | None = None,
        lw: float | str | None = None,
        labelloc: str | None = None,
        labelsize: float | str | None = None,
        ticklabelsize: float | str | None = None,
        labelweight: str | None = None,
        labelrotation: float | None = None,
        extendsize: float | str | None = None,
        extendfrac: float | None = None,
        extendrect: bool | None = None,
        values: Any = None,
        center_levels: bool | None = None,
        frame: bool | None = None,
        frameon: bool | None = None,
        framealpha: float | None = None,
        discrete: bool | None = None,
        levels: Any = None,
        norm: Any = None,
        locator: Any = None,
        formatter: Any = None,
        format: Any = None,
        align: str | None = None,
        queue: bool = False,
        **extra_kwargs: Any,
    ) -> Axes:
        """Add an outer or inset axes-level colorbar (auto-discrete for ``contourf``).

        Parameters
        ----------
        mappable : Mappable, str, or sequence, optional
            Color-mapped artist returned by ``imshow``/``pcolormesh``/``contourf``/``scatter``,
            or a colormap name.
        loc : str, default "r"
            Outer side (``"r"``, ``"l"``, ``"t"``, ``"b"``) or inset corner (``"ur"``, ``"ul"``, …).
        label : str, optional
            Colorbar axis label.
        ticks, ticklabels : sequence, optional
            Explicit tick positions and labels.
        extend : {"neither", "min", "max", "both"}, optional
            Pointed out-of-range end caps.

        Returns
        -------
        Axes
            This axes for chaining.

        Example
        -------
        >>> fig, ax = plt.subplots(); m = ax.imshow(z, cmap="viridis")
        >>> ax.colorbar(m, loc="r", label="Intensity")
        """
        if ticklabels is None and labels is not None:
            ticklabels = labels
        if minorticks is None and tickminor is not None:
            minorticks = tickminor
        # Record minorlocator when numeric/locator/sequence minorticks is given
        if (
            minorticks is not None
            and minorticks is not False
            and not isinstance(minorticks, bool)
        ):
            if hasattr(minorticks, "tick_values"):
                self._minorlocator = minorticks
            elif isinstance(minorticks, (int, float, np.number)):
                try:
                    import matplotlib.ticker as _mticker

                    self._minorlocator = _mticker.MultipleLocator(float(minorticks))
                except Exception:
                    step_m = float(minorticks)

                    class _SimpleMultipleLocator:
                        def __init__(self, base: float) -> None:
                            self._base = base

                        def tick_values(self, lo: float, hi: float) -> np.ndarray:
                            k0 = math.floor(lo / self._base) - 1
                            k1 = math.ceil(hi / self._base) + 1
                            return np.arange(k0, k1 + 1, dtype=np.float64) * self._base

                    self._minorlocator = _SimpleMultipleLocator(step_m)
            elif isinstance(minorticks, (list, tuple, np.ndarray)):
                vals_m = np.asarray(minorticks, dtype=np.float64).ravel()

                class _SimpleFixedLocator:
                    def __init__(self, locs: np.ndarray) -> None:
                        self._locs = locs

                    def tick_values(self, lo: float, hi: float) -> np.ndarray:
                        return self._locs

                self._minorlocator = _SimpleFixedLocator(vals_m)

        # Distinguish a color-list mappable (e.g. ["r", "b", "g", "k", "w"]) and
        # an artist-handle list (e.g. hs = ax.line(data)) from a single Mappable.
        if isinstance(mappable, (list, tuple)):
            if len(mappable) == 0:
                mappable = None
            elif all(
                isinstance(item, str)
                or (
                    isinstance(item, (tuple, list))
                    and len(item) in (3, 4)
                    and all(isinstance(v, (int, float, np.number)) for v in item)
                )
                for item in mappable
            ):
                if cmap is None:
                    cmap = Colormap(list(mappable))
                mappable = None
            else:
                # Sequence of artist handles / mappables
                artist_colors = [
                    getattr(item, "_color", None)
                    for item in mappable
                    if getattr(item, "_color", None) is not None
                ]
                first_mappable = next(
                    (item for item in mappable if isinstance(item, Mappable)), None
                )
                if first_mappable is not None:
                    mappable = first_mappable
                elif artist_colors and cmap is None:
                    cmap = Colormap(artist_colors)
                    mappable = None
                else:
                    mappable = mappable[0]
        if extend is not None and str(extend).strip().lower() not in _VALID_EXTEND:
            raise ValueError(
                f"colorbar extend must be one of {sorted(_VALID_EXTEND)}, got {extend!r}"
            )
        if isinstance(mappable, str) or hasattr(mappable, "to_plotato_name"):
            if cmap is None:
                cmap = mappable
            m = None
        elif isinstance(mappable, _ArtistHandle):
            if cmap is None and getattr(mappable, "_color", None) is not None:
                cmap = Colormap([mappable._color, mappable._color])
            m = self._last_mappable
        else:
            m = mappable if mappable is not None else self._last_mappable
        m_cmap = getattr(m, "colormap", None) if m is not None else None
        m_vmin = getattr(m, "vmin", None) if m is not None else None
        m_vmax = getattr(m, "vmax", None) if m is not None else None
        m_norm = getattr(m, "norm", None) if m is not None else None
        m_levels = getattr(m, "levels", None) if m is not None else None
        resolved_cmap = (
            self._register_cmap(cmap, cmap_kw=cmap_kw)
            if (cmap is not None or cmap_kw)
            else (m_cmap if m_cmap is not None else self._default_cmap())
        )
        resolved_vmin = (
            float(vmin)
            if vmin is not None
            else (float(m_vmin) if m_vmin is not None else 0.0)
        )
        resolved_vmax = (
            float(vmax)
            if vmax is not None
            else (float(m_vmax) if m_vmax is not None else 1.0)
        )
        eff_side = side if side is not None else loc
        is_inset = str(eff_side).strip().lower() in _INSET_COLORBAR_LOCS
        raw_len = _coerce_colorbar_length(
            length if length is not None else shrink, is_inset=is_inset
        )
        inset_length = raw_len if is_inset else None
        outer_length_frac = (
            max(0.05, min(1.0, float(raw_len)))
            if (not is_inset and raw_len is not None)
            else None
        )
        eff_frame = frameon if frameon is not None else frame

        cb_norm: Any = _unwrap_plotato_spec(norm) if norm is not None else None
        eff_ticks = ticks
        if cb_norm is None:
            if values is not None:
                val_seq = (
                    list(values)
                    if not isinstance(values, np.ndarray)
                    else values.ravel().tolist()
                )
                if len(val_seq) > 0 and any(isinstance(v, str) for v in val_seq):
                    if ticklabels is None:
                        ticklabels = [str(v) for v in val_seq]
                    val_arr = np.arange(len(val_seq), dtype=np.float64)
                    if eff_ticks is None:
                        eff_ticks = val_arr.tolist()
                else:
                    val_arr = np.asarray(values, dtype=np.float64).ravel()
                val_edges = _compute_edges(val_arr).tolist()
                if len(val_edges) >= 2:
                    cb_norm = {
                        "kind": "boundary",
                        "boundaries": [float(v) for v in val_edges],
                    }
                    if vmin is None:
                        resolved_vmin = float(val_edges[0])
                    if vmax is None:
                        resolved_vmax = float(val_edges[-1])
            elif levels is not None:
                if isinstance(levels, (int, np.integer)):
                    edges = np.linspace(
                        resolved_vmin, resolved_vmax, max(2, int(levels)) + 1
                    ).tolist()
                else:
                    edges = [
                        float(v)
                        for v in np.asarray(levels, dtype=np.float64).ravel()
                        if np.isfinite(v)
                    ]
                if len(edges) >= 2:
                    cb_norm = {"kind": "boundary", "boundaries": edges}
            elif discrete is True:
                if m_norm is not None and getattr(m_norm, "kind", None) in (
                    "boundary",
                    "discrete",
                ):
                    cb_norm = _unwrap_plotato_spec(m_norm)
                else:
                    edges = (
                        m_levels
                        if (m_levels is not None and len(m_levels) >= 2)
                        else np.linspace(resolved_vmin, resolved_vmax, 11).tolist()
                    )
                    if m_norm is not None:
                        cb_norm = {
                            "kind": "discrete",
                            "boundaries": edges,
                            "inner": _unwrap_plotato_spec(m_norm),
                        }
                    else:
                        cb_norm = {"kind": "boundary", "boundaries": edges}
            elif (
                discrete is not False
                and m_norm is not None
                and getattr(m_norm, "kind", None) in ("boundary", "discrete")
            ):
                cb_norm = _unwrap_plotato_spec(m_norm)
            elif discrete is not False and m_levels is not None and len(m_levels) >= 2:
                if m_norm is not None:
                    cb_norm = {
                        "kind": "discrete",
                        "boundaries": m_levels,
                        "inner": _unwrap_plotato_spec(m_norm),
                    }
                else:
                    cb_norm = {"kind": "boundary", "boundaries": m_levels}
            elif m_norm is not None:
                cb_norm = _unwrap_plotato_spec(m_norm)

        if isinstance(eff_ticks, (int, float, np.number)) and not isinstance(
            eff_ticks, bool
        ):
            step_t = float(eff_ticks)
            if step_t > 0.0 and resolved_vmax > resolved_vmin:
                k0 = math.ceil((resolved_vmin - 1e-9) / step_t)
                k1 = math.floor((resolved_vmax + 1e-9) / step_t)
                eff_ticks = [float(round(k * step_t, 10)) for k in range(k0, k1 + 1)]
            else:
                eff_ticks = None
        if (
            center_levels
            and eff_ticks is None
            and isinstance(cb_norm, dict)
            and "boundaries" in cb_norm
        ):
            b = cb_norm["boundaries"]
            if len(b) >= 2:
                eff_ticks = [
                    0.5 * (float(b[i]) + float(b[i + 1])) for i in range(len(b) - 1)
                ]

        cb_locator: Any = None
        if locator is not None:
            cb_locator, cb_loc_obj = _extract_locator_spec(locator)
            if cb_locator is None and cb_loc_obj is not None and eff_ticks is None:
                eff_ticks = [
                    float(v)
                    for v in cb_loc_obj.tick_values(resolved_vmin, resolved_vmax)
                ]

        raw_formatter = formatter if formatter is not None else format
        cb_formatter: Any = None
        if raw_formatter is not None:
            cb_formatter, _ = _extract_formatter_spec(raw_formatter)
        elif ticklabels is not None:
            cb_formatter = {"kind": "fixed", "labels": [str(s) for s in ticklabels]}

        eff_extend = (
            extend
            if extend is not None
            else (getattr(mappable, "extend", None) if mappable is not None else None)
        )
        eff_label = (
            label
            if label is not None
            else (
                getattr(mappable, "cbar_label", None) if mappable is not None else None
            )
        )
        cb_kw: dict[str, Any] = {
            "side": eff_side,
            "colormap": resolved_cmap,
            "vmin": resolved_vmin,
            "vmax": resolved_vmax,
            "label": eff_label,
            "ticks": eff_ticks,
            "width_pt": _coerce_colorbar_width_pt(width),
            "pad_pt": _coerce_unit_pt(pad),
            "extend": str(eff_extend).strip().lower()
            if eff_extend is not None
            else None,
            "length": inset_length,
            "frameon": bool(eff_frame) if eff_frame is not None else None,
            "framealpha": float(framealpha) if framealpha is not None else None,
            "norm": cb_norm,
            "length_frac": outer_length_frac,
            "draw_edges": bool(drawedges) if drawedges is not None else None,
            "reverse": bool(reverse) if reverse is not None else None,
            "tick_loc": tickloc,
            "tick_len_pt": _coerce_unit_pt(ticklen),
            "tick_dir": str(tickdir) if tickdir is not None else None,
            "minor_ticks": bool(minorticks) if minorticks is not None else None,
            "label_loc": str(labelloc) if labelloc is not None else None,
            "label_size": _coerce_fontsize_pt(labelsize),
            "tick_label_size": _coerce_fontsize_pt(ticklabelsize),
            "label_weight": str(labelweight) if labelweight is not None else None,
            "label_rotation": float(labelrotation)
            if labelrotation is not None
            else None,
            "extend_size_pt": _coerce_unit_pt(extendsize)
            if extendsize is not None
            else (float(extendfrac) * 72.0 if extendfrac is not None else None),
            "extend_rect": bool(extendrect) if extendrect is not None else None,
            "locator": cb_locator,
            "formatter": cb_formatter,
            "align": str(align) if align is not None else None,
        }
        target_key = ("axes", self._id, None, None, None, None)
        norm_loc = _normalize_guide_loc(eff_side, "r")
        if self._figure is not None and hasattr(self._figure, "_handle_colorbar_queue"):
            cb_id, slot_ref = self._figure._handle_colorbar_queue(
                target_key=target_key,
                norm_loc=norm_loc,
                queue=bool(queue),
                cb_kw=cb_kw,
                explicit_cmap=(cmap is not None or bool(cmap_kw)),
                explicit_vmin=(vmin is not None),
                explicit_vmax=(vmax is not None),
            )
            proxy = self._figure._make_colorbar_proxy(
                cb_id, slot_ref, host_ax=self, fallback=self
            )
            if isinstance(m, Mappable):
                m._bind_colorbar(
                    proxy,
                    explicit_cmap=(cmap is not None or bool(cmap_kw)),
                    explicit_vmin=(vmin is not None),
                    explicit_vmax=(vmax is not None),
                    explicit_norm=(norm is not None or levels is not None),
                )
            return proxy
        self._handle.add_colorbar(
            target_kind="axes",
            axes_id=self._id,
            **cb_kw,
        )
        return self

    # ------------------------------------------------------------------
    # Astropy WCSAxes Drop-In Proxy API
    # ------------------------------------------------------------------

    @property
    def coords(self) -> WcsCoordsProxy:
        """Return the drop-in Astropy `WCSAxes.coords` proxy for this axes."""
        if self._coords_proxy is None:
            self._coords_proxy = WcsCoordsProxy(self)
        return self._coords_proxy

    def get_transform(self, frame: str = "world") -> WcsTransform:
        """Return a `WcsTransform` token for `frame` (`'world'`, `'galactic'`, `'icrs'`, `'fk5'`, `'ecliptic'`)."""
        return WcsTransform(self, frame=frame)

    def get_coords_overlay(
        self,
        frame: str,
        *,
        show_grid: bool = True,
        grid_color: str | None = None,
        grid_alpha: float = 0.65,
        grid_linestyle: str = ":",
        grid_linewidth: float = 0.6,
        spacing_lon_deg: float | None = None,
        spacing_lat_deg: float | None = None,
        formatter_lon: str | None = None,
        formatter_lat: str | None = None,
        show_top_ticks: bool = True,
        show_right_ticks: bool = True,
        label_lon: str | None = None,
        label_lat: str | None = None,
    ) -> WcsOverlayProxy:
        """Add and return a `WcsOverlayProxy` for a secondary sky coordinate frame."""
        overlay_idx = self._handle.add_wcs_overlay(
            self._id,
            str(frame),
            show_grid=bool(show_grid),
            grid_color=grid_color,
            grid_alpha=float(grid_alpha),
            grid_linestyle=str(grid_linestyle),
            grid_linewidth=float(grid_linewidth),
            spacing_lon_deg=spacing_lon_deg,
            spacing_lat_deg=spacing_lat_deg,
            formatter_lon=formatter_lon,
            formatter_lat=formatter_lat,
            show_top_ticks=bool(show_top_ticks),
            show_right_ticks=bool(show_right_ticks),
            label_lon=label_lon,
            label_lat=label_lat,
        )
        return WcsOverlayProxy(self, overlay_idx, str(frame))

    def add_beam(
        self,
        major: Any,
        minor: Any,
        pa: float = 0.0,
        corner: str = "bottom left",
        *,
        facecolor: str | None = None,
        edgecolor: str | None = None,
        frame: bool = True,
        pad: float = 0.05,
    ) -> Axes:
        """Draw a synthesized radio/sub-mm beam ellipse (`major`, `minor` in deg or `astropy.units.Quantity`)."""
        self._handle.set_wcs_beam(
            self._id,
            float(_to_deg(major)),  # type: ignore[arg-type]
            float(_to_deg(minor)),  # type: ignore[arg-type]
            pa_deg=float(pa),
            corner=str(corner),
            facecolor=facecolor,
            edgecolor=edgecolor,
            frame=bool(frame),
            pad_frac=float(pad),
        )
        return self

    def add_scalebar(
        self,
        length: Any,
        label: str | None = None,
        corner: str = "bottom right",
        *,
        color: str | None = None,
        linewidth: float = 1.8,
        frame: bool = True,
        pad: float = 0.05,
    ) -> Axes:
        """Draw an angular scalebar (`length` in deg or `astropy.units.Quantity`)."""
        self._handle.set_wcs_scalebar(
            self._id,
            float(_to_deg(length)),  # type: ignore[arg-type]
            label=str(label) if label is not None else None,
            corner=str(corner),
            color=color,
            linewidth=float(linewidth),
            frame=bool(frame),
            pad_frac=float(pad),
        )
        return self

    def pixel_to_world(self, px: float, py: float) -> tuple[float, float] | None:
        """Convert 0-indexed pixel `(px, py)` to sky `(ra_deg, dec_deg)` on a native WCS axes."""
        return self._handle.wcs_pixel_to_world(self._id, float(px), float(py))

    def world_to_pixel(
        self, ra_deg: float, dec_deg: float
    ) -> tuple[float, float] | None:
        """Convert sky `(ra_deg, dec_deg)` to 0-indexed pixel `(px, py)` on a native WCS axes."""
        return self._handle.wcs_world_to_pixel(self._id, float(ra_deg), float(dec_deg))

    # ------------------------------------------------------------------
    # Scientific Projections (plotato.sci_proj)
    # ------------------------------------------------------------------

    def stereonet(self, kind: str = "schmidt", **kwargs: Any) -> Axes:
        """Configure this axes as a lower-hemisphere Wulff or Schmidt stereonet."""
        from .sci_proj import stereonet as _stereonet

        return _stereonet.stereonet_grid(self, kind=kind, **kwargs)

    def stereonet_planes(self, strikes: Any, dips: Any = None, **kwargs: Any) -> Any:
        """Plot planar features as lower-hemisphere stereonet great-circle traces."""
        from .sci_proj import stereonet as _stereonet

        return _stereonet.stereonet_planes(self, strikes, dips, **kwargs)

    def stereonet_poles(
        self,
        trends_or_strikes: Any,
        plunges_or_dips: Any = None,
        from_planes: bool = False,
        **kwargs: Any,
    ) -> Any:
        """Plot lower-hemisphere lineations or plane normal poles on a stereonet."""
        from .sci_proj import stereonet as _stereonet

        return _stereonet.stereonet_poles(
            self,
            trends_or_strikes,
            plunges_or_dips,
            from_planes=from_planes,
            **kwargs,
        )

    def stereonet_small_circle(
        self, trend: float, plunge: float, half_angle: float, **kwargs: Any
    ) -> Any:
        """Plot a conical small circle around ``(trend, plunge)`` on a stereonet."""
        from .sci_proj import stereonet as _stereonet

        return _stereonet.stereonet_small_circle(
            self, trend, plunge, half_angle, **kwargs
        )

    def ipf_triangle(self, orientations: Any = None, **kwargs: Any) -> Any:
        """Configure a cubic ``[001]-[101]-[111]`` inverse pole figure (IPF) triangle."""
        from .sci_proj import stereonet as _stereonet

        return _stereonet.ipf_triangle(self, orientations, **kwargs)

    def smith(self, admittance: bool = False, vswr: Any = None, **kwargs: Any) -> Axes:
        """Configure this axes as a Smith chart and render its impedance grid."""
        from .sci_proj import smith as _smith

        return _smith.smith_grid(self, admittance=admittance, vswr=vswr, **kwargs)

    def smith_impedance(
        self,
        z: Any,
        z0: float = 50.0,
        freqs: Any = None,
        **kwargs: Any,
    ) -> np.ndarray:
        """Plot a complex impedance sweep ``z`` normalized by ``z0`` on a Smith chart."""
        from .sci_proj import smith as _smith

        return _smith.smith_impedance(self, z, z0=z0, freqs=freqs, **kwargs)

    def skewt(self, p_min: float = 100.0, p_max: float = 1050.0, **kwargs: Any) -> Axes:
        """Configure this axes as a Skew-T log-P atmospheric thermodynamic diagram."""
        from .sci_proj import skewt as _skewt

        return _skewt.skewt_grid(self, p_min=p_min, p_max=p_max, **kwargs)

    def skewt_sounding(
        self,
        pressure: Any,
        temperature: Any,
        dewpoint: Any = None,
        parcel: bool = False,
        shade_cape: bool = False,
        **kwargs: Any,
    ) -> Any:
        """Plot an atmospheric sounding profile on a Skew-T log-P diagram."""
        from .sci_proj import skewt as _skewt

        return _skewt.skewt_sounding(
            self,
            pressure,
            temperature,
            dewpoint=dewpoint,
            parcel=parcel,
            shade_cape=shade_cape,
            **kwargs,
        )

    def poincare(self, distance_rings: Any = None, **kwargs: Any) -> Axes:
        """Configure this axes as a Poincare disk and draw its hyperbolic grid."""
        from .sci_proj import poincare as _poincare

        return _poincare.poincare_grid(self, distance_rings=distance_rings, **kwargs)

    def poincare_geodesics(self, edges: Any, **kwargs: Any) -> Axes:
        """Plot hyperbolic geodesic arcs between point pairs in the Poincare disk."""
        from .sci_proj import poincare as _poincare

        return _poincare.poincare_geodesics(self, edges, **kwargs)

    def poincare_nodes(self, points: Any, labels: Any = None, **kwargs: Any) -> Axes:
        """Plot hyperbolic nodes and optional annotations in the Poincare disk."""
        from .sci_proj import poincare as _poincare

        return _poincare.poincare_nodes(self, points, labels=labels, **kwargs)

    def quaternary(
        self,
        labels: Sequence[str] | None = ("A", "B", "C", "D"),
        azim: float = 35.0,
        elev: float = 22.0,
        **kwargs: Any,
    ) -> Axes:
        """Configure this axes as a 4-component quaternary tetrahedral diagram."""
        from .sci_proj import quaternary as _quaternary

        return _quaternary.quaternary_frame(
            self, labels=labels, azim=azim, elev=elev, **kwargs
        )

    def quaternary_scatter(self, a: Any, b: Any, c: Any, d: Any, **kwargs: Any) -> Any:
        """Plot 4-component quaternary compositions as depth-sorted scatter points."""
        from .sci_proj import quaternary as _quaternary

        return _quaternary.quaternary_scatter(self, a, b, c, d, **kwargs)

    def quaternary_line(self, a: Any, b: Any, c: Any, d: Any, **kwargs: Any) -> Any:
        """Plot a 4-component quaternary composition path inside the tetrahedron."""
        from .sci_proj import quaternary as _quaternary

        return _quaternary.quaternary_line(self, a, b, c, d, **kwargs)

    def broken_axis(
        self,
        xlims: Sequence[Any] | np.ndarray | None = None,
        ylims: Sequence[Any] | np.ndarray | None = None,
        *,
        wspace: float | str = 0.05,
        hspace: float | str = 0.05,
        d: float | None = 0.015,
        diag_size: float | None = None,
        tilt: float | None = None,
        width_ratios: Sequence[float] | None = None,
        height_ratios: Sequence[float] | None = None,
        despine: bool | None = None,
        xlabel: str | None = None,
        ylabel: str | None = None,
        title: str | None = None,
        grid: bool | None = None,
        xscale: Any = None,
        yscale: Any = None,
        apply_ratios: bool = True,
        **format_kw: Any,
    ) -> Any:
        """Convert this empty axes slot into an embedded :class:`BrokenAxes`.

        Subdivides only this axes' local ``[0..1, 0..1]`` slot into isolated
        broken-axis child sub-axes without disturbing the parent figure handle,
        sibling axes, parent grid ratios, or existing guide queues.
        """
        from .sci_proj import broken_axis as _broken_axis

        return _broken_axis.broken_axes_in_axes(
            self,
            xlims=xlims,
            ylims=ylims,
            wspace=wspace,
            hspace=hspace,
            d=d,
            diag_size=diag_size,
            tilt=tilt,
            width_ratios=width_ratios,
            height_ratios=height_ratios,
            despine=despine,
            xlabel=xlabel,
            ylabel=ylabel,
            title=title,
            grid=grid,
            xscale=xscale,
            yscale=yscale,
            apply_ratios=apply_ratios,
            **format_kw,
        )

    broken_axes = broken_axis

    # ------------------------------------------------------------------
    # Chemistry, Spectroscopy & Electrochemistry (plotato.chem)
    # ------------------------------------------------------------------

    def energy_diagram(self, states_or_pathways: Any, **kwargs: Any) -> Axes:
        """Draw a reaction coordinate energy-level diagram."""
        from .chem import energy as _energy

        return _energy.energy_diagram(self, states_or_pathways, **kwargs)

    def spectrum(self, x: Any, y: Any, kind: str = "nmr", **kwargs: Any) -> Any:
        """Plot a chemical spectrum dispatched by ``kind`` (NMR, IR, MS, or generic)."""
        from .chem import spectroscopy as _spectroscopy

        return _spectroscopy.spectrum(self, x, y, kind=kind, **kwargs)

    def nmr_spectrum(self, ppm: Any, intensity: Any, **kwargs: Any) -> Any:
        """Plot an NMR spectrum with chemical-shift axis, peaks, and integrals."""
        from .chem import spectroscopy as _spectroscopy

        return _spectroscopy.nmr_spectrum(self, ppm, intensity, **kwargs)

    def ir_spectrum(self, wavenumber: Any, signal: Any, **kwargs: Any) -> Any:
        """Plot an IR spectrum with diagnostic functional-group bands."""
        from .chem import spectroscopy as _spectroscopy

        return _spectroscopy.ir_spectrum(self, wavenumber, signal, **kwargs)

    def ms_mirror(
        self,
        mz_top: Any,
        int_top: Any,
        mz_bot: Any,
        int_bot: Any,
        **kwargs: Any,
    ) -> Any:
        """Plot a head-to-tail mass spectrum mirror comparison with cosine similarity."""
        from .chem import spectroscopy as _spectroscopy

        return _spectroscopy.ms_mirror(self, mz_top, int_top, mz_bot, int_bot, **kwargs)

    def cyclic_voltammetry(self, potential: Any, current: Any, **kwargs: Any) -> Any:
        """Plot a cyclic voltammogram with sweep arrows and peak annotations."""
        from .chem import electrochem as _electrochem

        return _electrochem.cyclic_voltammetry(self, potential, current, **kwargs)

    def nyquist(self, z_real: Any, z_imag: Any = None, **kwargs: Any) -> Any:
        """Plot an electrochemical impedance spectroscopy (EIS) Nyquist plot."""
        from .chem import electrochem as _electrochem

        return _electrochem.nyquist(self, z_real, z_imag=z_imag, **kwargs)

    def arrhenius(self, temp_k: Any, rate_k: Any, **kwargs: Any) -> Any:
        """Plot an Arrhenius or Eyring kinetics fit with activation-energy badge."""
        from .chem import electrochem as _electrochem

        return _electrochem.arrhenius(self, temp_k, rate_k, **kwargs)

    def tie_line(
        self, p1: Any, p2: Any, x0: Any = None, **kwargs: Any
    ) -> dict[str, Any]:
        """Draw a binary or ternary phase-diagram tie line with lever-rule fractions."""
        from .chem import phase_mol as _phase_mol

        return _phase_mol.tie_line(self, p1, p2, x0=x0, **kwargs)

    def molecule2d(self, atoms_or_preset: Any, bonds: Any = None, **kwargs: Any) -> Any:
        """Render a 2D skeletal chemical structure on this axes or as an inset."""
        from .chem import phase_mol as _phase_mol

        return _phase_mol.molecule2d(self, atoms_or_preset, bonds=bonds, **kwargs)

    # ------------------------------------------------------------------
    # Biology, Genomics, Biostatistics & Clinical (plotato.bio)
    # ------------------------------------------------------------------

    def stat_annotate(self, pairs: Any, **kwargs: Any) -> list[Any]:
        """Add publication-grade statistical significance brackets to this axes."""
        from .bio import stat_brackets as _stat_brackets

        return _stat_brackets.stat_annotate(self, pairs, **kwargs)

    def kaplan_meier(self, *args: Any, **kwargs: Any) -> Any:
        """Plot Kaplan-Meier survival curves with Greenwood CI bands and log-rank test."""
        from .bio import survival_dose as _survival_dose

        return _survival_dose.kaplan_meier(self, *args, **kwargs)

    def dose_response(
        self, doses: Any = None, responses: Any = None, **kwargs: Any
    ) -> Any:
        """Plot 4-parameter logistic (Hill) dose-response curves on a log10 dose axis."""
        from .bio import survival_dose as _survival_dose

        return _survival_dose.dose_response(self, doses, responses, **kwargs)

    def manhattan(
        self, chroms: Any, positions: Any, pvalues: Any, **kwargs: Any
    ) -> Axes:
        """Plot a GWAS Manhattan plot across chromosomes."""
        from .bio import genomics as _genomics

        return _genomics.manhattan(self, chroms, positions, pvalues, **kwargs)

    def miami(
        self,
        chroms: Any,
        positions: Any,
        p_top: Any,
        p_bottom: Any,
        **kwargs: Any,
    ) -> Axes:
        """Plot a mirrored GWAS Miami plot comparing two traits across chromosomes."""
        from .bio import genomics as _genomics

        return _genomics.miami(self, chroms, positions, p_top, p_bottom, **kwargs)

    def dotplot(self, pct_expressed: Any, mean_expr: Any, **kwargs: Any) -> Mappable:
        """Plot a single-cell gene expression dot plot."""
        from .bio import genomics as _genomics

        return _genomics.dotplot(self, pct_expressed, mean_expr, **kwargs)

    def gene_track(self, exons: Any, **kwargs: Any) -> Axes:
        """Plot a genomic exon/intron gene model with optional splice junctions and coverage."""
        from .bio import genomics as _genomics

        return _genomics.gene_track(self, exons, **kwargs)

    def seqlogo(self, matrix: Any, **kwargs: Any) -> Axes:
        """Plot a DNA, RNA, or protein information-content sequence logo."""
        from .bio import genomics as _genomics

        return _genomics.seqlogo(self, matrix, **kwargs)

    def phylo_tree(self, newick: Any, **kwargs: Any) -> dict[str, tuple[float, float]]:
        """Render a phylogenetic tree from a Newick string or file."""
        from .bio import phylogeny as _phylogeny

        return _phylogeny.phylo_tree(self, newick, **kwargs)

    def waterfall(self, changes: Any, **kwargs: Any) -> Any:
        """Plot an oncology RECIST tumor-response waterfall chart."""
        from .bio import clinical as _clinical

        return _clinical.waterfall(self, changes, **kwargs)

    def swimmer(self, durations: Any, **kwargs: Any) -> Any:
        """Plot a clinical patient-trajectory swimmer plot."""
        from .bio import clinical as _clinical

        return _clinical.swimmer(self, durations, **kwargs)

    def oncoprint(self, alterations: Any, **kwargs: Any) -> Any:
        """Plot a multi-layer genomic alteration OncoPrint matrix."""
        from .bio import clinical as _clinical

        return _clinical.oncoprint(self, alterations, **kwargs)

    def ramachandran(self, phi: Any, psi: Any = None, **kwargs: Any) -> Any:
        """Plot protein backbone torsion angles on a Ramachandran plot."""
        from .bio import clinical as _clinical

        return _clinical.ramachandran(self, phi, psi=psi, **kwargs)

    def cytometry_gate(self, x: Any, y: Any, polygon: Any, **kwargs: Any) -> Any:
        """Plot flow cytometry events with a polygon gate and inside/outside statistics."""
        from .bio import cytometry_circos as _cytometry_circos

        return _cytometry_circos.cytometry_gate(self, x, y, polygon, **kwargs)
