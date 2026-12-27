"""Shared geometry, artist proxy, and helper utilities for Plotato Axes."""

from __future__ import annotations

import contextlib
import json
import math
import sys
import types
import typing
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

from . import data as _mp_data
from .colors import Colormap, Cycle, parse_color_rgba, rgba_to_hex
from .rc import rc
from .tickers import Formatter as _resolve_formatter
from .tickers import Locator as _resolve_locator
from .units import units as _units
from .wcs import WcsTransform

if TYPE_CHECKING:
    from .axes import Axes

_VALID_EXTEND = frozenset({"neither", "min", "max", "both"})


class _BboxMixin:
    """Lightweight pure-Python Matplotlib-compatible 2D bounding box shim."""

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


class _CompositeTransformMixin:
    """Lightweight composition of two 2D transforms (`first` then `second`)."""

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


class _Affine2DMixin:
    """Lightweight pure-Python Matplotlib-compatible 2D affine transform shim."""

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


def _find_axes_layout_and_bounds(
    layout: Mapping[str, Any], axes_id: int
) -> tuple[Mapping[str, Any], Sequence[float], Sequence[float]] | None:
    """Locate ``(plot_box, x_bounds, y_bounds)`` for ``axes_id`` including twins, panels, and insets."""

    def _walk(
        entry: Any,
    ) -> tuple[Mapping[str, Any], Sequence[float], Sequence[float]] | None:
        if not isinstance(entry, Mapping):
            return None
        own_pb = entry.get("plot_box")
        own_xb = entry.get("x_bounds")
        own_yb = entry.get("y_bounds")
        if int(entry.get("axes_id", -1)) == axes_id:
            if isinstance(own_pb, Mapping):
                xb = (
                    own_xb
                    if isinstance(own_xb, Sequence) and len(own_xb) == 2
                    else (0.0, 1.0)
                )
                yb = (
                    own_yb
                    if isinstance(own_yb, Sequence) and len(own_yb) == 2
                    else (0.0, 1.0)
                )
                return (own_pb, xb, yb)
            return None

        for tw_key, default_kind in (("twin_x", "TwinX"), ("twin_y", "TwinY")):
            tw = entry.get(tw_key)
            if isinstance(tw, Mapping) and int(tw.get("axes_id", -1)) == axes_id:
                pb = (
                    tw.get("plot_box")
                    if isinstance(tw.get("plot_box"), Mapping)
                    else own_pb
                )
                if not isinstance(pb, Mapping):
                    return None
                kind = str(tw.get("kind") or default_kind)
                tw_bounds = tw.get("bounds")
                if kind == "TwinY":
                    xb = (
                        tw_bounds
                        if isinstance(tw_bounds, Sequence) and len(tw_bounds) == 2
                        else (
                            own_xb
                            if isinstance(own_xb, Sequence) and len(own_xb) == 2
                            else (0.0, 1.0)
                        )
                    )
                    yb = (
                        own_yb
                        if isinstance(own_yb, Sequence) and len(own_yb) == 2
                        else (0.0, 1.0)
                    )
                else:
                    xb = (
                        own_xb
                        if isinstance(own_xb, Sequence) and len(own_xb) == 2
                        else (0.0, 1.0)
                    )
                    yb = (
                        tw_bounds
                        if isinstance(tw_bounds, Sequence) and len(tw_bounds) == 2
                        else (
                            own_yb
                            if isinstance(own_yb, Sequence) and len(own_yb) == 2
                            else (0.0, 1.0)
                        )
                    )
                return (pb, xb, yb)

        for tw in entry.get("extra_twins") or ():
            if isinstance(tw, Mapping) and int(tw.get("axes_id", -1)) == axes_id:
                pb = (
                    tw.get("plot_box")
                    if isinstance(tw.get("plot_box"), Mapping)
                    else own_pb
                )
                if not isinstance(pb, Mapping):
                    return None
                kind = str(tw.get("kind") or "TwinX")
                tw_bounds = tw.get("bounds")
                if kind == "TwinY":
                    xb = (
                        tw_bounds
                        if isinstance(tw_bounds, Sequence) and len(tw_bounds) == 2
                        else (
                            own_xb
                            if isinstance(own_xb, Sequence) and len(own_xb) == 2
                            else (0.0, 1.0)
                        )
                    )
                    yb = (
                        own_yb
                        if isinstance(own_yb, Sequence) and len(own_yb) == 2
                        else (0.0, 1.0)
                    )
                else:
                    xb = (
                        own_xb
                        if isinstance(own_xb, Sequence) and len(own_xb) == 2
                        else (0.0, 1.0)
                    )
                    yb = (
                        tw_bounds
                        if isinstance(tw_bounds, Sequence) and len(tw_bounds) == 2
                        else (
                            own_yb
                            if isinstance(own_yb, Sequence) and len(own_yb) == 2
                            else (0.0, 1.0)
                        )
                    )
                return (pb, xb, yb)

        for container_key in ("panels", "insets"):
            for wrapper in entry.get(container_key) or ():
                if isinstance(wrapper, Mapping):
                    found = _walk(wrapper.get("axes"))
                    if found is not None:
                        return found
        return None

    for ax_item in layout.get("axes") or ():
        found = _walk(ax_item)
        if found is not None:
            return found
    return None


def _classify_transform(
    transform: Any,
    *,
    target_ax: Any = None,
    target_fig: Any = None,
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
    owner: Any,
    *,
    target_ax: Any = None,
    target_fig: Any = None,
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
    transform: Any,
    *,
    target_ax: Any = None,
    target_fig: Any = None,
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


class _AxesTransformProxyMixin:
    """Live display-pixel transform proxy for ``ax.transData``, ``ax.transAxes``, and blended axis transforms."""

    def __init__(
        self,
        ax: Axes,
        coord_system: str = "data",
        inverse: bool = False,
    ) -> None:
        self._ax = ax
        self._coord_system = str(coord_system)
        self._inverse = bool(inverse)

    @property
    def _plotato_coord_system(self) -> str | None:
        if self._inverse:
            return None
        return self._coord_system

    def _bounds_and_box(
        self,
    ) -> tuple[float, float, float, float, float, float, float, float]:
        fig = getattr(self._ax, "_figure", None)
        dpi = float(getattr(fig, "dpi", 150.0))
        handle = getattr(self._ax, "_handle", None)
        if handle is None and fig is not None:
            handle = getattr(fig, "_handle", None)
        if handle is not None and hasattr(handle, "layout_json"):
            try:
                layout = json.loads(handle.layout_json())
                raw_dpi = layout.get("dpi")
                if raw_dpi is not None and float(raw_dpi) > 0.0:
                    dpi = float(raw_dpi)
                scale = dpi / 72.0
                fig_h_pt = float(layout.get("figure_height_pt") or 0.0)
                found = _find_axes_layout_and_bounds(layout, int(self._ax._id))
                if found is not None:
                    pb, xb, yb = found
                    x0, x1 = float(xb[0]), float(xb[1])
                    y0, y1 = float(yb[0]), float(yb[1])
                    if getattr(self._ax, "_invert_x", False) and x0 < x1:
                        x0, x1 = x1, x0
                    if getattr(self._ax, "_invert_y", False) and y0 < y1:
                        y0, y1 = y1, y0
                    pb_x = float(pb.get("x", 0.0))
                    pb_y = float(pb.get("y", 0.0))
                    pb_w = float(pb.get("width", 200.0))
                    pb_h = float(pb.get("height", 150.0))
                    by_pt = (
                        fig_h_pt - (pb_y + pb_h)
                        if math.isfinite(fig_h_pt) and fig_h_pt > 0.0
                        else pb_y
                    )
                    return (
                        x0,
                        x1,
                        y0,
                        y1,
                        pb_x * scale,
                        by_pt * scale,
                        max(1.0, pb_w * scale),
                        max(1.0, pb_h * scale),
                    )
            except Exception:
                pass
        x0, x1 = self._ax.get_xlim()
        y0, y1 = self._ax.get_ylim()
        return (x0, x1, y0, y1, 0.0, 0.0, 300.0, 200.0)

    def _axis_scales(self) -> tuple[Any, Any, bool, bool]:
        from .annotate_helpers import _get_axes_scale_and_inversion

        return _get_axes_scale_and_inversion(self._ax)

    def transform(self, values: Any) -> np.ndarray:
        """Transform 2D point(s) between this coordinate system and bottom-origin display pixels."""
        arr = np.asarray(values, dtype=np.float64)
        is_1d = arr.ndim == 1
        if arr.size == 0:
            return np.empty(arr.shape, dtype=np.float64)
        pts = arr.reshape(1, 2) if is_1d else arr.reshape(-1, 2)
        x0, x1, y0, y1, bx, by, bw, bh = self._bounds_and_box()
        x_is_data = self._coord_system in ("data", "xaxis")
        y_is_data = self._coord_system in ("data", "yaxis")
        xscale: Any = "Linear"
        yscale: Any = "Linear"
        inv_x = x0 > x1
        inv_y = y0 > y1
        if x_is_data or y_is_data:
            xscale, yscale, cfg_inv_x, cfg_inv_y = self._axis_scales()
            inv_x = inv_x or cfg_inv_x
            inv_y = inv_y or cfg_inv_y

        out = np.empty_like(pts, dtype=np.float64)

        def _data_to_frac_arr(
            vals: np.ndarray, lo: float, hi: float, sc: Any, inv: bool
        ) -> np.ndarray:
            if sc is None or sc == "Linear":
                s_lo, s_hi = (hi, lo) if (inv and lo < hi) else (lo, hi)
                span = (s_hi - s_lo) if abs(s_hi - s_lo) > 1e-12 else 1.0
                return (vals - s_lo) / span
            from .patches import _scale_forward_scalar

            s_lo, s_hi = (hi, lo) if lo > hi else (lo, hi)
            f0 = _scale_forward_scalar(s_lo, sc)
            f1 = _scale_forward_scalar(s_hi, sc)
            if not (math.isfinite(f0) and math.isfinite(f1) and abs(f1 - f0) > 1e-15):
                s_l, s_h = (hi, lo) if (inv and lo < hi) else (lo, hi)
                span = (s_h - s_l) if abs(s_h - s_l) > 1e-12 else 1.0
                return (vals - s_l) / span
            fv = np.array(
                [_scale_forward_scalar(float(v), sc) for v in vals], dtype=np.float64
            )
            u = (fv - f0) / (f1 - f0)
            return (1.0 - u) if inv else u

        def _frac_to_data_arr(
            fracs: np.ndarray, lo: float, hi: float, sc: Any, inv: bool
        ) -> np.ndarray:
            if sc is None or sc == "Linear":
                s_lo, s_hi = (hi, lo) if (inv and lo < hi) else (lo, hi)
                span = (s_hi - s_lo) if abs(s_hi - s_lo) > 1e-12 else 1.0
                return s_lo + fracs * span
            from .patches import _scale_forward_scalar, _scale_inverse_scalar

            s_lo, s_hi = (hi, lo) if lo > hi else (lo, hi)
            f0 = _scale_forward_scalar(s_lo, sc)
            f1 = _scale_forward_scalar(s_hi, sc)
            if not (math.isfinite(f0) and math.isfinite(f1) and abs(f1 - f0) > 1e-15):
                s_l, s_h = (hi, lo) if (inv and lo < hi) else (lo, hi)
                span = (s_h - s_l) if abs(s_h - s_l) > 1e-12 else 1.0
                return s_l + fracs * span
            u_eff = (1.0 - fracs) if inv else fracs
            return np.array(
                [_scale_inverse_scalar(f0 + float(u) * (f1 - f0), sc) for u in u_eff],
                dtype=np.float64,
            )

        if not self._inverse:
            if x_is_data:
                out[:, 0] = (
                    bx + _data_to_frac_arr(pts[:, 0], x0, x1, xscale, inv_x) * bw
                )
            else:
                out[:, 0] = bx + pts[:, 0] * bw
            if y_is_data:
                out[:, 1] = (
                    by + _data_to_frac_arr(pts[:, 1], y0, y1, yscale, inv_y) * bh
                )
            else:
                out[:, 1] = by + pts[:, 1] * bh
        else:
            fx = (pts[:, 0] - bx) / bw
            fy = (pts[:, 1] - by) / bh
            if x_is_data:
                out[:, 0] = _frac_to_data_arr(fx, x0, x1, xscale, inv_x)
            else:
                out[:, 0] = fx
            if y_is_data:
                out[:, 1] = _frac_to_data_arr(fy, y0, y1, yscale, inv_y)
            else:
                out[:, 1] = fy
        return out[0] if is_1d else out

    def transform_point(self, point: Sequence[float]) -> np.ndarray:
        """Transform a single 2D point ``(x, y)``."""
        pt = np.asarray(point, dtype=np.float64).ravel()
        return self.transform(pt[:2])

    def transform_bbox(self, bbox: _Bbox) -> _Bbox:
        """Transform a ``_Bbox`` through this transform."""
        return bbox.transformed(self)

    def inverted(self) -> _AxesTransformProxy:
        """Return the inverse transform proxy."""
        return _AxesTransformProxy(
            self._ax, coord_system=self._coord_system, inverse=not self._inverse
        )

    def __add__(self, other: Any) -> Any:
        if hasattr(other, "transform"):
            return _CompositeTransform(self, other)
        return NotImplemented

    def __radd__(self, other: Any) -> Any:
        if hasattr(other, "transform"):
            return _CompositeTransform(other, self)
        return NotImplemented

    def __repr__(self) -> str:
        inv_s = ", inverse=True" if self._inverse else ""
        return (
            f"_AxesTransformProxy(axes_id={self._ax._id}, "
            f"coord_system={self._coord_system!r}{inv_s})"
        )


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


def _coerce_geo_lines(val: Any) -> tuple[float | None, list[float] | None]:
    """Parse UltraPlot `lonlines` / `latlines` into `(step_deg, explicit_lines)`."""
    if val is None or isinstance(val, bool):
        return None, None
    if isinstance(val, (int, float, np.number)):
        return float(val), None
    if isinstance(val, (Sequence, np.ndarray)) and not isinstance(val, (str, bytes)):
        arr = np.asarray(val, dtype=np.float64).ravel()
        vals = [float(v) for v in arr if math.isfinite(float(v))]
        if not vals:
            return None, None
        return None, vals
    return float(val), None


def _normalize_geo_side_spec(val: Any, *, is_lon: bool) -> tuple[bool, str]:
    """Parse a single `lonlabels` or `latlabels` argument into `(enabled, rust_side_str)`."""
    if isinstance(val, bool):
        return (True, "default") if val else (False, "")
    if isinstance(val, str):
        tok = val.strip().lower()
        if tok in ("", "none", "false", "off", "neither"):
            return False, ""
        if tok in ("true", "on"):
            return True, "default"
        if tok == "both":
            return True, "bt" if is_lon else "lr"
        if tok == "all":
            return True, "lrtb"
        word_map = {
            "bottom": "b",
            "top": "t",
            "left": "l",
            "right": "r",
            "bottomtop": "bt",
            "topbottom": "bt",
            "bottom_top": "bt",
            "top_bottom": "bt",
            "leftright": "lr",
            "rightleft": "lr",
            "left_right": "lr",
            "right_left": "lr",
        }
        chars = word_map.get(tok, tok)
        sides = "".join(ch for ch in ("b", "t", "l", "r") if ch in chars)
        if sides:
            return True, sides
        return True, "default"
    if isinstance(val, (tuple, list)):
        if len(val) == 2:
            if is_lon:
                sides = ("b" if bool(val[0]) else "") + ("t" if bool(val[1]) else "")
            else:
                sides = ("l" if bool(val[0]) else "") + ("r" if bool(val[1]) else "")
            return bool(sides), sides
        if len(val) == 4:
            l_on, r_on, b_on, t_on = (bool(v) for v in val)
            sides = (
                ("b" if b_on else "")
                + ("t" if t_on else "")
                + ("l" if l_on else "")
                + ("r" if r_on else "")
            )
            return bool(sides), sides
    return (True, "default") if bool(val) else (False, "")


def _parse_geo_label_sides(
    labels: Any,
    lonlabels: Any,
    latlabels: Any,
) -> tuple[bool | None, bool | None, bool | None, str | None, str | None]:
    """Parse UltraPlot `(labels, lonlabels, latlabels)` into booleans and Rust side strings."""
    show_labels: bool | None = None
    show_lon_labels: bool | None = None
    show_lat_labels: bool | None = None
    lon_label_sides: str | None = None
    lat_label_sides: str | None = None

    if labels is not None:
        if isinstance(labels, bool):
            show_labels = labels
            if labels:
                lon_label_sides = "default"
                lat_label_sides = "default"
            else:
                lon_label_sides = ""
                lat_label_sides = ""
        elif isinstance(labels, str):
            tok = labels.strip().lower()
            if tok in ("", "none", "false", "off", "neither"):
                show_labels = False
                lon_label_sides = ""
                lat_label_sides = ""
            elif tok in ("true", "on"):
                show_labels = True
                lon_label_sides = "default"
                lat_label_sides = "default"
            elif tok in ("all", "both"):
                show_labels = True
                show_lon_labels = True
                show_lat_labels = True
                lon_label_sides = "bt"
                lat_label_sides = "lr"
            else:
                word_map = {
                    "bottom": "b",
                    "top": "t",
                    "left": "l",
                    "right": "r",
                }
                chars = word_map.get(tok, tok)
                lon_s = ("b" if "b" in chars else "") + ("t" if "t" in chars else "")
                lat_s = ("l" if "l" in chars else "") + ("r" if "r" in chars else "")
                show_lon_labels = bool(lon_s)
                show_lat_labels = bool(lat_s)
                show_labels = show_lon_labels or show_lat_labels
                lon_label_sides = lon_s
                lat_label_sides = lat_s
        elif isinstance(labels, (tuple, list)):
            if len(labels) == 4:
                l_on, r_on, b_on, t_on = (bool(v) for v in labels)
                lon_s = ("b" if b_on else "") + ("t" if t_on else "")
                lat_s = ("l" if l_on else "") + ("r" if r_on else "")
                show_lon_labels = bool(lon_s)
                show_lat_labels = bool(lat_s)
                show_labels = show_lon_labels or show_lat_labels
                lon_label_sides = lon_s
                lat_label_sides = lat_s
            else:
                show_labels = any(bool(v) for v in labels)
        else:
            show_labels = bool(labels)

    if lonlabels is not None:
        lon_on, lon_s = _normalize_geo_side_spec(lonlabels, is_lon=True)
        show_lon_labels = lon_on
        lon_label_sides = lon_s
        if show_lon_labels and show_labels is None:
            show_labels = True

    if latlabels is not None:
        lat_on, lat_s = _normalize_geo_side_spec(latlabels, is_lon=False)
        show_lat_labels = lat_on
        lat_label_sides = lat_s
        if show_lat_labels and show_labels is None:
            show_labels = True

    return (
        show_labels,
        show_lon_labels,
        show_lat_labels,
        lon_label_sides,
        lat_label_sides,
    )


def _parse_geo_labels(
    labels: Any,
    lonlabels: Any,
    latlabels: Any,
) -> tuple[bool | None, bool | None, bool | None]:
    sl, sllon, sllat, _, _ = _parse_geo_label_sides(labels, lonlabels, latlabels)
    return sl, sllon, sllat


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
    from .axes import Axes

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
        from .axes import Axes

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


class _StickyEdgesMixin:
    """Matplotlib-compatible `artist.sticky_edges` container."""

    def __init__(self) -> None:
        self.x: list[float] = []
        self.y: list[float] = []


class _ArtistBaseMixin:
    """Base class providing a no-op `draw()` so Seaborn's `super(...).draw(renderer)` succeeds."""

    def draw(self, renderer: Any = None) -> None:
        return None


class _ArtistHandleMixin:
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


class _SpineProxyMixin:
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


class _TickLabelProxyMixin:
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


class _TextProxyMixin:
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
        # Optional persistence hook (e.g. live legend label proxies from `ax.get_texts()`).
        self._on_color_change: Any = None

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
        cb = getattr(self, "_on_color_change", None)
        if cb is None:
            self._color = color
            return
        from .colors import _normalize_color_string

        norm = _normalize_color_string(color)
        self._color = norm
        cb(norm)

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


class _AxisLabelProxyMixin:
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


class _GeoFormatterProxyMixin:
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


class _GridlinerProxyMixin:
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


class _GeoModuleProxyMixin:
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


class _ExternalContextMixin:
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


class _AxisProxyMixin:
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


class _MappableMixin:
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


_SKIP_CLASS_ATTRS = frozenset(
    {
        "__module__",
        "__doc__",
        "__dict__",
        "__weakref__",
        "__annotations__",
        "__firstlineno__",
        "__static_attributes__",
        "__slots__",
    }
)


def _rebind_code_qualname(
    code: types.CodeType, old_prefix: str, new_prefix: str
) -> types.CodeType:
    if not hasattr(code, "co_qualname"):
        return code
    changed = False
    new_consts: list[Any] = []
    for c in code.co_consts:
        if isinstance(c, types.CodeType):
            nc = _rebind_code_qualname(c, old_prefix, new_prefix)
            if nc is not c:
                changed = True
            new_consts.append(nc)
        else:
            new_consts.append(c)
    qn = code.co_qualname
    new_qn = qn
    if qn == old_prefix:
        new_qn = new_prefix
    elif qn.startswith(old_prefix + "."):
        new_qn = new_prefix + qn[len(old_prefix) :]
    if new_qn != qn or changed:
        return code.replace(co_qualname=new_qn, co_consts=tuple(new_consts))
    return code


def _rebind_function(
    fn: types.FunctionType,
    target_globals: dict[str, Any],
    module_name: str,
    qualname: str | None = None,
    memo: dict[int, Any] | None = None,
    *,
    _rebind_overloads: bool = True,
) -> types.FunctionType:
    """Rebind a function to ``target_globals`` while preserving aliases, closures, co_qualname, and overloads."""
    if memo is not None and id(fn) in memo:
        return memo[id(fn)]

    wrapped = getattr(fn, "__wrapped__", None)
    if (
        isinstance(wrapped, types.FunctionType)
        and fn.__code__.co_name == "helper"
        and fn.__globals__.get("__name__") == "contextlib"
    ):
        new_wrapped = _rebind_function(
            wrapped,
            target_globals,
            module_name,
            qualname=qualname,
            memo=memo,
            _rebind_overloads=_rebind_overloads,
        )
        rebound = contextlib.contextmanager(new_wrapped)
        rebound.__module__ = module_name
        if qualname is not None:
            rebound.__qualname__ = qualname
        if memo is not None:
            memo[id(fn)] = rebound
        return rebound

    orig_overloads = (
        typing.get_overloads(fn)
        if _rebind_overloads and hasattr(typing, "get_overloads")
        else ()
    )

    old_qualname = fn.__qualname__
    new_qualname = qualname if qualname is not None else old_qualname
    code = _rebind_code_qualname(fn.__code__, old_qualname, new_qualname)

    rebound = types.FunctionType(
        code,
        target_globals,
        name=fn.__name__,
        argdefs=fn.__defaults__,
        closure=fn.__closure__,
    )
    rebound.__kwdefaults__ = fn.__kwdefaults__
    rebound.__annotations__ = dict(fn.__annotations__)
    rebound.__doc__ = fn.__doc__
    rebound.__dict__.update(fn.__dict__)
    rebound.__module__ = module_name
    rebound.__qualname__ = new_qualname
    if hasattr(fn, "__type_params__"):
        rebound.__type_params__ = fn.__type_params__

    if orig_overloads:
        for ov in orig_overloads:
            if isinstance(ov, types.FunctionType):
                rebound_ov = _rebind_function(
                    ov,
                    target_globals,
                    module_name,
                    qualname=new_qualname,
                    memo=None,
                    _rebind_overloads=False,
                )
                typing.overload(rebound_ov)

    if memo is not None:
        memo[id(fn)] = rebound
    return rebound


def _rebind_descriptor(
    obj: Any,
    target_globals: dict[str, Any],
    module_name: str,
    owner_name: str,
    memo: dict[int, Any],
) -> Any:
    if id(obj) in memo:
        return memo[id(obj)]
    if isinstance(obj, property):
        fget = (
            _rebind_function(
                obj.fget,
                target_globals,
                module_name,
                qualname=f"{owner_name}.{obj.fget.__name__}",
                memo=memo,
            )
            if isinstance(obj.fget, types.FunctionType)
            else obj.fget
        )
        fset = (
            _rebind_function(
                obj.fset,
                target_globals,
                module_name,
                qualname=f"{owner_name}.{obj.fset.__name__}",
                memo=memo,
            )
            if isinstance(obj.fset, types.FunctionType)
            else obj.fset
        )
        fdel = (
            _rebind_function(
                obj.fdel,
                target_globals,
                module_name,
                qualname=f"{owner_name}.{obj.fdel.__name__}",
                memo=memo,
            )
            if isinstance(obj.fdel, types.FunctionType)
            else obj.fdel
        )
        out: Any = property(fget, fset, fdel, obj.__doc__)
        memo[id(obj)] = out
        return out
    if isinstance(obj, staticmethod) and isinstance(obj.__func__, types.FunctionType):
        out = staticmethod(
            _rebind_function(
                obj.__func__,
                target_globals,
                module_name,
                qualname=f"{owner_name}.{obj.__func__.__name__}",
                memo=memo,
            )
        )
        memo[id(obj)] = out
        return out
    if isinstance(obj, classmethod) and isinstance(obj.__func__, types.FunctionType):
        out = classmethod(
            _rebind_function(
                obj.__func__,
                target_globals,
                module_name,
                qualname=f"{owner_name}.{obj.__func__.__name__}",
                memo=memo,
            )
        )
        memo[id(obj)] = out
        return out
    if isinstance(obj, types.FunctionType):
        return _rebind_function(
            obj,
            target_globals,
            module_name,
            qualname=f"{owner_name}.{obj.__name__}",
            memo=memo,
        )
    return obj


def _attach_mixin_members(
    target_cls: type,
    mixins: Sequence[type],
    target_globals: dict[str, Any],
    module_name: str,
) -> None:
    """Attach mixin methods/descriptors directly onto ``target_cls`` with public identity."""
    memo: dict[int, Any] = {}
    for mixin in mixins:
        for attr_name, raw_val in mixin.__dict__.items():
            if attr_name in _SKIP_CLASS_ATTRS or attr_name in target_cls.__dict__:
                continue
            rebound = _rebind_descriptor(
                raw_val, target_globals, module_name, target_cls.__name__, memo
            )
            setattr(target_cls, attr_name, rebound)
    if hasattr(target_cls, "__static_attributes__"):
        merged = set(getattr(target_cls, "__static_attributes__", ()))
        for mixin in mixins:
            merged.update(getattr(mixin, "__static_attributes__", ()))
        target_cls.__static_attributes__ = tuple(sorted(merged))


def _rebind_module_objects(
    target_globals: dict[str, Any],
    module_name: str,
    source_prefix: str,
    *,
    bind_map: Mapping[str, Any] | None = None,
    submodules: Sequence[str] = (),
) -> None:
    """Rebind split-module functions and classes to ``target_globals`` and public ``__module__``."""
    memo: dict[int, Any] = {}
    visited_classes: set[int] = set()
    for name, obj in list(target_globals.items()):
        obj_mod = getattr(obj, "__module__", None)
        if not isinstance(obj_mod, str) or not obj_mod.startswith(source_prefix):
            continue
        if isinstance(obj, type):
            if id(obj) in visited_classes:
                continue
            visited_classes.add(id(obj))
            obj.__module__ = module_name
            for attr_name, raw_val in list(obj.__dict__.items()):
                if attr_name in _SKIP_CLASS_ATTRS:
                    continue
                rebound = _rebind_descriptor(
                    raw_val, target_globals, module_name, obj.__name__, memo
                )
                if rebound is not raw_val:
                    setattr(obj, attr_name, rebound)
        elif isinstance(obj, types.FunctionType):
            target_globals[name] = _rebind_function(
                obj,
                target_globals,
                module_name,
                qualname=obj.__qualname__,
                memo=memo,
            )
    if bind_map:
        for mod_name in submodules:
            submod = sys.modules.get(mod_name)
            if submod is not None:
                for bname, bval in bind_map.items():
                    setattr(submod, bname, bval)


# Placeholders replaced by `plotato.axes` upon initialization so sibling `_axes_*` modules
# can resolve class names at import time without circular imports.
if TYPE_CHECKING:
    from .axes import (
        Mappable,
        _Affine2D,
        _ArtistBase,
        _ArtistHandle,
        _ArtistList,
        _AxesTransformProxy,
        _AxisLabelProxy,
        _AxisProxy,
        _Bbox,
        _CompositeTransform,
        _ExternalContext,
        _GeoFormatterProxy,
        _GeoModuleProxy,
        _GridlinerProxy,
        _SpineProxy,
        _StickyEdges,
        _TextProxy,
        _TickLabelProxy,
    )
else:
    _Bbox: Any = _BboxMixin
    _CompositeTransform: Any = _CompositeTransformMixin
    _Affine2D: Any = _Affine2DMixin
    _AxesTransformProxy: Any = _AxesTransformProxyMixin
    _StickyEdges: Any = _StickyEdgesMixin
    _ArtistBase: Any = _ArtistBaseMixin
    _ArtistHandle: Any = _ArtistHandleMixin
    _ArtistList: Any = list
    _SpineProxy: Any = _SpineProxyMixin
    _TickLabelProxy: Any = _TickLabelProxyMixin
    _TextProxy: Any = _TextProxyMixin
    _AxisLabelProxy: Any = _AxisLabelProxyMixin
    _GeoFormatterProxy: Any = _GeoFormatterProxyMixin
    _GridlinerProxy: Any = _GridlinerProxyMixin
    _GeoModuleProxy: Any = _GeoModuleProxyMixin
    _ExternalContext: Any = _ExternalContextMixin
    _AxisProxy: Any = _AxisProxyMixin
    Mappable: Any = _MappableMixin
