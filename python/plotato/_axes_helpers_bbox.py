"""Bounding box and 2D transform helpers for Plotato Axes."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any
from ._typing import ArrayLike, TransformLike
import numpy as np

if TYPE_CHECKING:
    pass


_VALID_EXTEND = frozenset({"neither", "min", "max", "both"})


class _Bbox:
    """Lightweight pure-Python Matplotlib-compatible 2D bounding box shim."""

    __slots__ = ("_points",)

    def __init__(self, points: object) -> None:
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

    def transformed(self, transform: TransformLike) -> _Bbox:
        corners = np.array(
            [
                [self.x0, self.y0],
                [self.x1, self.y0],
                [self.x1, self.y1],
                [self.x0, self.y1],
            ],
            dtype=np.float64,
        )
        tf_fn = getattr(transform, "transform", None)
        if not callable(tf_fn):
            raise TypeError(f"Transform {transform!r} has no callable .transform()")
        t_pts = np.asarray(tf_fn(corners), dtype=np.float64)
        return _Bbox.from_extents(
            float(np.min(t_pts[:, 0])),
            float(np.min(t_pts[:, 1])),
            float(np.max(t_pts[:, 0])),
            float(np.max(t_pts[:, 1])),
        )

    def __eq__(self, other: object) -> bool:
        if isinstance(other, _Bbox):
            return bool(np.array_equal(self._points, other._points))
        return NotImplemented

    def __repr__(self) -> str:
        return f"_Bbox([[{self.x0!r}, {self.y0!r}], [{self.x1!r}, {self.y1!r}]])"


class _CompositeTransform:
    """Lightweight composition of two 2D transforms (`first` then `second`)."""

    __slots__ = ("_first", "_second")

    def __init__(self, first: Any, second: Any) -> None:
        self._first: Any = first
        self._second: Any = second

    def transform(self, values: ArrayLike) -> np.ndarray:
        return np.asarray(
            self._second.transform(self._first.transform(values)), dtype=np.float64
        )

    def transform_point(self, point: Sequence[float]) -> np.ndarray:
        pt = np.asarray(point, dtype=np.float64)
        out = self.transform(pt.reshape(1, 2))
        return out[0]

    def inverted(self) -> _CompositeTransform:
        return _CompositeTransform(self._second.inverted(), self._first.inverted())

    def __add__(self, other: object) -> _CompositeTransform:
        if hasattr(other, "transform"):
            return _CompositeTransform(self, other)
        return NotImplemented


class _Affine2D:
    """Lightweight pure-Python Matplotlib-compatible 2D affine transform shim."""

    __slots__ = ("_mtx",)

    def __init__(self, matrix: ArrayLike | None = None) -> None:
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

    def transform(self, values: ArrayLike) -> np.ndarray:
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

    def __add__(self, other: object) -> Any:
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

    def __radd__(self, other: object) -> object:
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


def _classify_transform(
    transform: TransformLike | None,
    *,
    target_ax: object = None,
    target_fig: object = None,
) -> tuple[str | None, Any]:
    """Classify a coordinate transform spec into ``(kind, owner)``.

    ``kind`` is one of ``"data"``, ``"axes"``, ``"figure"``, ``"xaxis"``,
    ``"yaxis"``, or ``None`` for unrecognized/custom transforms.
    """
    if transform is None:
        return ("data", None)
    if isinstance(transform, str):
        key = " ".join(transform.strip().lower().replace("_", " ").split())
        if key == "data":
            return ("data", None)
        if key in ("axes", "ax", "axes fraction"):
            return ("axes", None)
        if key in ("figure", "fig", "figure fraction"):
            return ("figure", None)
        if key in ("xaxis", "xaxis transform", "blended xaxis"):
            return ("xaxis", None)
        if key in ("yaxis", "yaxis transform", "blended yaxis"):
            return ("yaxis", None)
        return (None, None)

    cs = getattr(transform, "_plotato_coord_system", None)
    if isinstance(cs, str) and not getattr(transform, "_inverse", False):
        cs_norm = cs.strip().lower()
        if cs_norm in ("data", "axes", "xaxis", "yaxis"):
            return (cs_norm, getattr(transform, "_ax", None))
        if cs_norm == "figure":
            return ("figure", getattr(transform, "_figure", None))

    if target_ax is not None:
        if transform is getattr(target_ax, "transAxes", None):
            return ("axes", target_ax)
        if transform is getattr(target_ax, "transData", None):
            return ("data", target_ax)
    eff_fig = (
        target_fig if target_fig is not None else getattr(target_ax, "_figure", None)
    )
    if eff_fig is not None and transform is getattr(eff_fig, "transFigure", None):
        return ("figure", eff_fig)
    return (None, None)


def _validate_transform_owner(
    kind: str | None,
    owner: object,
    *,
    target_ax: object = None,
    target_fig: object = None,
) -> None:
    """Raise ``ValueError`` if ``owner`` belongs to a different ``Figure``."""
    if owner is None or kind is None:
        return
    eff_fig = (
        target_fig if target_fig is not None else getattr(target_ax, "_figure", None)
    )
    eff_handle = (
        getattr(target_ax, "_handle", None)
        if target_ax is not None
        else getattr(eff_fig, "_handle", None)
    )
    if kind == "figure":
        if eff_fig is not None and owner is not eff_fig:
            owner_handle = getattr(owner, "_handle", None)
            if eff_handle is None or owner_handle is not eff_handle:
                raise ValueError(
                    "Transform belongs to a different Figure than the target axes/figure"
                )
        return
    if kind in ("data", "axes", "xaxis", "yaxis"):
        owner_handle = getattr(owner, "_handle", None)
        owner_fig = getattr(owner, "_figure", None)
        if (
            eff_handle is not None
            and owner_handle is not None
            and owner_handle is not eff_handle
        ):
            raise ValueError(
                "Transform belongs to a different Figure than the target axes/figure"
            )
        if eff_fig is not None and owner_fig is not None and owner_fig is not eff_fig:
            if eff_handle is None or owner_handle is not eff_handle:
                raise ValueError(
                    "Transform belongs to a different Figure than the target axes/figure"
                )


def _validate_transform_object(
    transform: TransformLike | None,
    *,
    target_ax: object = None,
    target_fig: object = None,
    _seen: set[int] | None = None,
) -> None:
    """Recursively validate that a transform (including ``_CompositeTransform``) belongs to the same Figure."""
    if transform is None or isinstance(transform, str):
        return
    if _seen is None:
        _seen = set()
    tid = id(transform)
    if tid in _seen:
        return
    _seen.add(tid)
    first = getattr(transform, "_first", None)
    second = getattr(transform, "_second", None)
    if first is not None or second is not None:
        _validate_transform_object(
            first, target_ax=target_ax, target_fig=target_fig, _seen=_seen
        )
        _validate_transform_object(
            second, target_ax=target_ax, target_fig=target_fig, _seen=_seen
        )
        return
    owner_ax = getattr(transform, "_ax", None)
    if owner_ax is not None:
        _validate_transform_owner(
            "axes", owner_ax, target_ax=target_ax, target_fig=target_fig
        )
        return
    owner_fig = getattr(transform, "_figure", None)
    if owner_fig is not None:
        _validate_transform_owner(
            "figure", owner_fig, target_ax=target_ax, target_fig=target_fig
        )
