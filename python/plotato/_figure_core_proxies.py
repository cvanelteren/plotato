"""Renderer, live-sync handle, canvas, and transform proxy classes for Plotato Figure."""

from __future__ import annotations

import json
import logging
import math
import weakref
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from ._typing import ArrayLike
import numpy as np


from ._plotato import FigureHandle
from .axes import (
    _Bbox,
    _CompositeTransform,
)

if TYPE_CHECKING:
    from .figure import Figure

    pass

_LOGGER = logging.getLogger("plotato")


class _FigureRenderer:
    """Lightweight renderer proxy for Matplotlib/UltraPlot compatibility."""

    def __init__(self, figure: Figure) -> None:
        self.figure = figure


_LIVE_MUTATING_PREFIXES: tuple[str, ...] = (
    "add_",
    "set_",
    "format_",
    "configure_",
    "clear_",
    "remove_",
    "update_",
    "patch_",
    "create_",
    "apply_",
    "register_",
    "inherit_",
)


class _LiveSyncHandle:
    """Zero-overhead transparent proxy over `FigureHandle` active only while a live window is open."""

    __slots__ = ("_raw", "_fig_ref")

    def __init__(self, raw_handle: FigureHandle, figure: Figure) -> None:
        if isinstance(raw_handle, _LiveSyncHandle):
            raw_handle = raw_handle._raw
        self._raw: FigureHandle = raw_handle
        self._fig_ref = weakref.ref(figure)

    def __getattr__(self, name: str) -> object:
        attr = getattr(self._raw, name)
        if not name.startswith(_LIVE_MUTATING_PREFIXES) or not callable(attr):
            return attr
        fig_ref = self._fig_ref

        def _sync_call(*args: object, **kwargs: object) -> object:
            result = attr(*args, **kwargs)
            fig = fig_ref()
            if fig is not None:
                fig._notify_live_viewer()
            return result

        return _sync_call


class _FigureCanvas:
    """Lightweight canvas proxy (`fig.canvas`) for Matplotlib/UltraPlot compatibility."""

    def __init__(self, figure: Figure) -> None:
        self.figure = figure
        self._renderer = _FigureRenderer(figure)

    def draw(self) -> None:
        """Flush pending guides, solve layout, and notify any open live viewer window."""
        self.figure._flush_guide_queue()
        self.figure._handle.layout_json()
        self.figure._notify_live_viewer()

    def draw_idle(self) -> None:
        """Trigger a canvas redraw (Matplotlib compatibility alias for :meth:`draw`)."""
        self.draw()

    def get_renderer(self) -> _FigureRenderer:
        """Return the lightweight renderer proxy associated with this canvas.

        Returns
        -------
        _FigureRenderer
            Matplotlib-compatible renderer proxy referencing the parent figure.
        """
        return self._renderer


class _FigureTransformProxy:
    """Live normalized figure-fraction-to-pixel transform proxy (``fig.transFigure``)."""

    __slots__ = ("_figure", "_inverse")

    def __init__(self, figure: Figure, inverse: bool = False) -> None:
        self._figure = figure
        self._inverse = bool(inverse)

    @property
    def _plotato_coord_system(self) -> str | None:
        if self._inverse:
            return None
        return "figure"

    def _figure_box_px(self) -> tuple[float, float]:
        dpi = float(getattr(self._figure, "dpi", 150.0))
        handle = getattr(self._figure, "_handle", None)
        if handle is not None and hasattr(handle, "layout_json"):
            try:
                layout = json.loads(handle.layout_json())
                raw_dpi = layout.get("dpi")
                if raw_dpi is not None and float(raw_dpi) > 0.0:
                    dpi = float(raw_dpi)
                scale = dpi / 72.0
                fw_pt = float(layout.get("figure_width_pt", 0.0))
                fh_pt = float(layout.get("figure_height_pt", 0.0))
                if (
                    math.isfinite(fw_pt)
                    and fw_pt > 0.0
                    and math.isfinite(fh_pt)
                    and fh_pt > 0.0
                ):
                    return (max(1.0, fw_pt * scale), max(1.0, fh_pt * scale))
            except (
                AttributeError,
                KeyError,
                RuntimeError,
                TypeError,
                ValueError,
            ) as exc:
                _LOGGER.debug(
                    "Failed to resolve figure canvas size from layout_json: %s", exc
                )
        get_size = getattr(self._figure, "get_size_inches", None)
        if callable(get_size):
            try:
                raw_sz = get_size()
                if isinstance(raw_sz, (tuple, list)) and len(raw_sz) == 2:
                    w_in, h_in = raw_sz
                    return (max(1.0, float(w_in) * dpi), max(1.0, float(h_in) * dpi))
            except (AttributeError, TypeError, ValueError) as _exc:
                _LOGGER.debug(
                    "_figure_core_proxies._figure_box_px: suppressed %s: %s",
                    type(_exc).__name__,
                    _exc,
                )
        return (6.4 * dpi, 4.8 * dpi)

    def transform(self, values: ArrayLike) -> np.ndarray:
        """Transform 2D point(s) between normalized figure coords ``[0, 1]^2`` and display pixels.

        Parameters
        ----------
        values : array-like of shape (2,) or (N, 2)
            Single ``(x, y)`` pair or array of 2D coordinates in figure fraction (or
            display pixels when inverted).

        Returns
        -------
        numpy.ndarray
            Transformed float64 coordinate array with the same shape as ``values``.
        """
        arr = np.asarray(values, dtype=np.float64)
        is_1d = arr.ndim == 1
        if arr.size == 0:
            return np.empty(arr.shape, dtype=np.float64)
        pts = arr.reshape(1, 2) if is_1d else arr.reshape(-1, 2)
        fw_px, fh_px = self._figure_box_px()
        out = np.empty_like(pts, dtype=np.float64)
        if not self._inverse:
            out[:, 0] = pts[:, 0] * fw_px
            out[:, 1] = pts[:, 1] * fh_px
        else:
            out[:, 0] = pts[:, 0] / fw_px
            out[:, 1] = pts[:, 1] / fh_px
        return out[0] if is_1d else out

    def transform_point(self, point: Sequence[float]) -> np.ndarray:
        """Transform a single 2D point ``(u, v)``.

        Parameters
        ----------
        point : sequence of 2 float
            Coordinate pair ``(u, v)`` to transform.

        Returns
        -------
        numpy.ndarray
            1D float64 array of shape ``(2,)`` with the transformed coordinates.
        """
        pt = np.asarray(point, dtype=np.float64).ravel()
        return self.transform(pt[:2])

    def transform_bbox(self, bbox: _Bbox) -> _Bbox:
        """Transform a bounding box through this figure transform.

        Parameters
        ----------
        bbox : _Bbox
            Axis-aligned bounding box to map through this transform.

        Returns
        -------
        _Bbox
            New transformed bounding box instance.
        """
        return bbox.transformed(self)

    def inverted(self) -> _FigureTransformProxy:
        """Return the inverse figure transform proxy.

        Returns
        -------
        _FigureTransformProxy
            Inverse transform mapping display pixels back to figure fractions (or vice versa).
        """
        return _FigureTransformProxy(self._figure, inverse=not self._inverse)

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
        return f"_FigureTransformProxy(coord_system='figure'{inv_s})"
