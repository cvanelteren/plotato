"""Axes transform proxy helper for Plotato Axes."""

from __future__ import annotations

import json
import logging
import math
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from ._typing import ArrayLike
import numpy as np

if TYPE_CHECKING:
    from .axes import Axes
from ._spec_tree import find_axes_layout_and_bounds as _find_axes_layout_and_bounds
from ._axes_helpers_bbox import _Bbox, _CompositeTransform

_LOGGER = logging.getLogger("plotato")


class _AxesTransformProxy:
    """Live display-pixel transform proxy for ``ax.transData``, ``ax.transAxes``, and blended axis transforms."""

    __slots__ = ("_ax", "_coord_system", "_inverse")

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
            except (
                AttributeError,
                IndexError,
                KeyError,
                RuntimeError,
                TypeError,
                ValueError,
            ) as exc:
                _LOGGER.debug(
                    "Failed to resolve transform metrics from layout_json: %s", exc
                )
        x0, x1 = self._ax.get_xlim()
        y0, y1 = self._ax.get_ylim()
        return (x0, x1, y0, y1, 0.0, 0.0, 300.0, 200.0)

    def _axis_scales(self) -> tuple[object, object, bool, bool]:
        from .annotate_helpers import _get_axes_scale_and_inversion

        return _get_axes_scale_and_inversion(self._ax)

    def transform(self, values: ArrayLike) -> np.ndarray:
        """Transform 2D point(s) between this coordinate system and bottom-origin display pixels.

        Parameters
        ----------
        values : array-like of float
            Single 2D point ``(x, y)`` of shape ``(2,)`` or an array of ``N``
            coordinate pairs of shape ``(N, 2)`` in the transform's source
            coordinate system (data, axes fraction, blended axis, or display
            pixels when inverted).

        Returns
        -------
        numpy.ndarray
            Transformed floating-point coordinates with shape ``(2,)`` for a
            1D input or ``(N, 2)`` for a 2D input.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> x = np.linspace(0.0, 4.0, 25)
        >>> fig, ax = plt.subplots()
        >>> ax.plot(x, np.cos(x))
        >>> ax.format(xlabel=r"Phase ($\\theta$)", ylabel="Amplitude ($A$)")
        >>> pixels = ax.transData.transform([[0.0, 1.0], [2.0, 0.0]])
        >>> assert pixels.shape == (2, 2)
        """
        arr = np.asarray(values, dtype=np.float64)
        is_1d = arr.ndim == 1
        if arr.size == 0:
            return np.empty(arr.shape, dtype=np.float64)
        pts = arr.reshape(1, 2) if is_1d else arr.reshape(-1, 2)
        x0, x1, y0, y1, bx, by, bw, bh = self._bounds_and_box()
        x_is_data = self._coord_system in ("data", "xaxis")
        y_is_data = self._coord_system in ("data", "yaxis")
        xscale: object = "Linear"
        yscale: object = "Linear"
        inv_x = x0 > x1
        inv_y = y0 > y1
        if x_is_data or y_is_data:
            xscale, yscale, cfg_inv_x, cfg_inv_y = self._axis_scales()
            inv_x = inv_x or cfg_inv_x
            inv_y = inv_y or cfg_inv_y

        out = np.empty_like(pts, dtype=np.float64)

        def _data_to_frac_arr(
            vals: np.ndarray, lo: float, hi: float, sc: object, inv: bool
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
            fracs: np.ndarray, lo: float, hi: float, sc: object, inv: bool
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
        """Transform a single 2D point ``(x, y)``.

        Parameters
        ----------
        point : Sequence[float]
            Two-element coordinate pair ``(x, y)`` in the source coordinate
            system (data, axes fraction, or display pixels when inverted).

        Returns
        -------
        numpy.ndarray
            One-dimensional array ``[x_out, y_out]`` of shape ``(2,)`` in the
            destination coordinate system.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> t = np.linspace(0.0, 10.0, 40)
        >>> fig, ax = plt.subplots()
        >>> ax.plot(t, np.exp(-0.25 * t))
        >>> ax.format(xlabel="Time ($t$)", ylabel="Decay ($y$)")
        >>> pt_px = ax.transData.transform_point((5.0, 0.5))
        >>> assert pt_px.shape == (2,)
        """
        pt = np.asarray(point, dtype=np.float64).ravel()
        return self.transform(pt[:2])

    def transform_bbox(self, bbox: _Bbox) -> _Bbox:
        """Transform a ``_Bbox`` through this transform.

        Parameters
        ----------
        bbox : _Bbox
            Axis-aligned 2D bounding box in the source coordinate system whose
            four corners are mapped through ``transform()``.

        Returns
        -------
        _Bbox
            Tight axis-aligned bounding box enclosing the transformed corners
            in the destination coordinate system.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> from plotato._axes_helpers import _Bbox
        >>> x = np.linspace(-2.0, 2.0, 30)
        >>> fig, ax = plt.subplots()
        >>> ax.plot(x, x ** 2)
        >>> box_px = ax.transData.transform_bbox(_Bbox.from_extents(-1.0, 0.0, 1.0, 2.0))
        >>> assert box_px.width > 0.0 and box_px.height > 0.0
        """
        return bbox.transformed(self)

    def inverted(self) -> _AxesTransformProxy:
        """Return the inverse transform proxy.

        Returns
        -------
        _AxesTransformProxy
            Inverse transform mapping display-pixel coordinates back into this
            proxy's source coordinate system (or vice versa if already inverted).

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> x = np.linspace(0.0, 6.0, 30)
        >>> fig, ax = plt.subplots()
        >>> ax.plot(x, np.sin(x))
        >>> px = ax.transData.transform_point((3.0, 0.25))
        >>> data_pt = ax.transData.inverted().transform_point(px)
        >>> assert np.allclose(data_pt, [3.0, 0.25], atol=1e-6)
        """
        return _AxesTransformProxy(
            self._ax, coord_system=self._coord_system, inverse=not self._inverse
        )

    def __add__(self, other: object) -> Any:
        if hasattr(other, "transform"):
            return _CompositeTransform(self, other)
        return NotImplemented

    def __radd__(self, other: object) -> object:
        if hasattr(other, "transform"):
            return _CompositeTransform(other, self)
        return NotImplemented

    def __repr__(self) -> str:
        inv_s = ", inverse=True" if self._inverse else ""
        return (
            f"_AxesTransformProxy(axes_id={self._ax._id}, "
            f"coord_system={self._coord_system!r}{inv_s})"
        )
