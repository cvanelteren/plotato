"""Drop-in Astropy `WCSAxes` proxy objects and unit/coordinate helpers for Plotato."""

from __future__ import annotations

import logging
from typing import Any, TYPE_CHECKING


if TYPE_CHECKING:
    from ._typing_protocols import _AxesMixinHost
    from .axes import Axes
from ._typing import ArrayLike, TransformLike

import numpy as np

from ._bridge import axes_bridge

_LOGGER = logging.getLogger("plotato")

_WORLD_TRANSFORM_FRAMES: frozenset[str] = frozenset(
    {"world", "galactic", "icrs", "fk5", "fk4", "ecliptic", "barycentrictrueecliptic"}
)

_LON_KEYS: frozenset[str] = frozenset(
    {"0", "ra", "lon", "glon", "l", "elon", "x", "lng"}
)
_LAT_KEYS: frozenset[str] = frozenset({"1", "dec", "lat", "glat", "b", "elat", "y"})


def _to_deg(val: Any) -> float | None:
    """Convert an `astropy.units.Quantity` or plain float degrees value to a Python `float`."""
    if val is None:
        return None
    to_val = getattr(val, "to_value", None)
    if callable(to_val):
        return float(np.asarray(to_val("deg"), dtype=np.float64))
    return float(np.asarray(val, dtype=np.float64))


def _to_deg_array(val: Any) -> np.ndarray:
    """Convert a scalar/sequence/`Quantity` into a contiguous 1D `float64` array of degrees."""
    if hasattr(val, "to_value") and callable(val.to_value):
        arr = np.asarray(val.to_value("deg"), dtype=np.float64)
    else:
        arr = np.asarray(val, dtype=np.float64)
    return np.ascontiguousarray(arr.ravel(), dtype=np.float64)


def _is_skycoord(obj: object) -> bool:
    return (
        obj is not None
        and hasattr(obj, "spherical")
        and hasattr(obj, "frame")
        and hasattr(obj, "transform_to")
    )


def _extract_skycoord_lonlat(
    coord: Any, target_frame: str | None = None
) -> tuple[np.ndarray, np.ndarray, str]:
    """Extract contiguous `(lon_deg, lat_deg, frame_name)` arrays from a duck-typed `SkyCoord`."""
    active = coord
    frame_name = str(getattr(getattr(coord, "frame", None), "name", "icrs")).lower()
    if target_frame is not None:
        tf = target_frame.strip().lower()
        if tf not in ("world", "", frame_name):
            active = coord.transform_to(tf)
            frame_name = tf
    sph = active.spherical
    lon = np.ascontiguousarray(
        np.asarray(sph.lon.deg, dtype=np.float64).ravel(), dtype=np.float64
    )
    lat = np.ascontiguousarray(
        np.asarray(sph.lat.deg, dtype=np.float64).ravel(), dtype=np.float64
    )
    return lon, lat, frame_name.upper()


def _resolve_coord_index(key: int | str) -> int:
    if isinstance(key, (int, np.integer)):
        idx = int(key)
        if idx not in (0, 1):
            raise IndexError(f"WCS coordinate index must be 0 or 1, got {key!r}")
        return idx
    if isinstance(key, str):
        low = key.strip().lower()
        if low in _LON_KEYS:
            return 0
        if low in _LAT_KEYS:
            return 1
        raise KeyError(f"Unknown WCS coordinate key: {key!r}")
    raise TypeError(f"WCS coordinate key must be int or str, got {type(key).__name__}")


def _is_wcs_transform(transform: TransformLike | None) -> bool:
    if isinstance(transform, WcsTransform):
        return True
    if isinstance(transform, str):
        return transform.strip().lower() in _WORLD_TRANSFORM_FRAMES
    return False


class WcsTransform:
    """Coordinate transform token returned by `ax.get_transform(frame)`."""

    def __init__(self, axes: Axes | _AxesMixinHost, frame: str = "world") -> None:
        self._axes = axes
        self.frame = str(frame).strip()

    @property
    def frame_arg(self) -> str | None:
        """Canonical uppercase WCS coordinate frame passed to native Rust transforms, or ``None``."""
        low = self.frame.lower()
        if low in ("", "world"):
            return getattr(self._axes, "_wcs_frame", None)
        return self.frame.upper()

    def world_to_pixel(
        self, lon: ArrayLike, lat: ArrayLike | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """Batch-transform world ``(lon, lat)`` degrees (or a ``SkyCoord``) into pixel ``(px, py)``.

        Parameters
        ----------
        lon : float, array-like, Quantity, or SkyCoord
            World longitude/RA values in degrees (or Astropy ``Quantity``), or a duck-typed
            Astropy ``SkyCoord`` supplying both longitude and latitude.
        lat : float, array-like, Quantity, or None, optional
            World latitude/Dec values in degrees (required unless ``lon`` is a ``SkyCoord``).

        Returns
        -------
        tuple of (numpy.ndarray, numpy.ndarray)
            1D float64 arrays ``(px, py)`` of 0-based pixel coordinates.
        """
        if _is_skycoord(lon):
            lon_arr, lat_arr, resolved_frame = _extract_skycoord_lonlat(
                lon, self.frame_arg
            )
            frame_arg = resolved_frame
        else:
            if lat is None:
                raise ValueError(
                    "world_to_pixel requires both lon and lat unless given a SkyCoord"
                )
            lon_arr = _to_deg_array(lon)
            lat_arr = _to_deg_array(lat)
            frame_arg = self.frame_arg
        px, py = axes_bridge(self._axes).wcs_world_to_pixel_batch(
            lon_arr, lat_arr, frame=frame_arg
        )
        return np.asarray(px, dtype=np.float64), np.asarray(py, dtype=np.float64)

    def pixel_to_world(self, px: object, py: object) -> tuple[np.ndarray, np.ndarray]:
        """Batch-transform pixel ``(px, py)`` coordinates into world ``(lon, lat)`` degrees.

        Parameters
        ----------
        px : float or array-like of float
            Scalar or 1D/N-D array of 0-based horizontal pixel coordinates to project onto sky coordinates.
        py : float or array-like of float
            Scalar or 1D/N-D array of 0-based vertical pixel coordinates paired with ``px``.

        Returns
        -------
        tuple of (numpy.ndarray, numpy.ndarray)
            1D float64 arrays ``(lon_deg, lat_deg)`` in the transform's celestial frame.
        """
        px_arr = np.ascontiguousarray(
            np.asarray(px, dtype=np.float64).ravel(), dtype=np.float64
        )
        py_arr = np.ascontiguousarray(
            np.asarray(py, dtype=np.float64).ravel(), dtype=np.float64
        )
        lon, lat = axes_bridge(self._axes).wcs_pixel_to_world_batch(
            px_arr, py_arr, frame=self.frame_arg
        )
        return np.asarray(lon, dtype=np.float64), np.asarray(lat, dtype=np.float64)

    def __repr__(self) -> str:
        return f"WcsTransform(axes_id={self._axes._id}, frame={self.frame!r})"


class WcsAxisCoord:
    """Proxy for a single WCS axis coordinate (`ax.coords[0]` / `ax.coords['ra']`)."""

    def __init__(
        self,
        axes: Axes | _AxesMixinHost,
        axis_index: int,
        overlay_idx: int | None = None,
    ) -> None:
        self._axes = axes
        self._axis_index = int(axis_index)
        self._overlay_idx = overlay_idx

    def _configure(self, **kwargs: object) -> None:
        bridge = axes_bridge(self._axes)
        if self._overlay_idx is None:
            bridge.configure_wcs(**kwargs)
        else:
            bridge.configure_wcs_overlay(self._overlay_idx, **kwargs)

    def set_axislabel(self, label: str, **kwargs: object) -> WcsAxisCoord:
        """Set the coordinate axis label.

        Parameters
        ----------
        label : str
            Axis label text string (e.g. ``"Right Ascension (J2000)"``).
        **kwargs : Any
            Additional Astropy ``WCSAxes`` compatibility keyword arguments (ignored).

        Returns
        -------
        WcsAxisCoord
            ``self`` for method chaining.
        """
        del kwargs
        if self._overlay_idx is None:
            if self._axis_index == 0:
                self._axes.set_xlabel(str(label))
            else:
                self._axes.set_ylabel(str(label))
        else:
            key = "label_lon" if self._axis_index == 0 else "label_lat"
            self._configure(**{key: str(label)})
        return self

    def set_major_formatter(self, formatter: str) -> WcsAxisCoord:
        """Set the tick label format specifier (e.g. ``'hh:mm:ss'``, ``'dd:mm'``, ``'d.dd'``).

        Parameters
        ----------
        formatter : str
            Sexagesimal or decimal angle formatter string.

        Returns
        -------
        WcsAxisCoord
            ``self`` for method chaining.
        """
        key = "formatter_lon" if self._axis_index == 0 else "formatter_lat"
        self._configure(**{key: str(formatter)})
        return self

    def set_ticks(
        self,
        spacing: Any = None,
        *,
        values: ArrayLike | None = None,
        number: int | None = None,
        **kwargs: object,
    ) -> WcsAxisCoord:
        """Configure WCS ticks via ``spacing``, ``values``, or approximate count ``number``.

        Parameters
        ----------
        spacing : float, Quantity, or sequence, optional
            Uniform tick interval in degrees (or Astropy ``Quantity``); if given as a
            sequence, treated as explicit ``values``.
        values : sequence of float or Quantity, optional
            Explicit world coordinate tick positions in degrees (or ``Quantity``).
        number : int, optional
            Approximate target tick count used to compute spacing across the field of view.
        **kwargs : Any
            Additional Astropy ``WCSAxes`` compatibility keyword arguments (ignored).

        Returns
        -------
        WcsAxisCoord
            ``self`` for method chaining.
        """
        del kwargs
        key = "spacing_lon_deg" if self._axis_index == 0 else "spacing_lat_deg"
        if values is None and spacing is not None:
            is_seq = isinstance(spacing, (list, tuple, np.ndarray)) or (
                hasattr(spacing, "ndim") and int(getattr(spacing, "ndim", 0)) > 0
            )
            if is_seq:
                values = spacing
                spacing = None

        if spacing is not None:
            spacing_deg = _to_deg(spacing)
            self._configure(**{key: spacing_deg})
            return self

        if values is not None:
            vals = _to_deg_array(values)
            self._tick_values = vals
            cfg_kw = {}
            if vals.size >= 2:
                diffs = np.diff(np.sort(vals))
                diffs = diffs[np.isfinite(diffs) & (diffs > 0.0)]
                if diffs.size > 0:
                    cfg_kw[key] = float(np.median(diffs))
            if self._overlay_idx is None:
                val_key = (
                    "tick_values_lon_deg"
                    if self._axis_index == 0
                    else "tick_values_lat_deg"
                )
                cfg_kw[val_key] = [float(v) for v in vals if np.isfinite(v)]
            if cfg_kw:
                self._configure(**cfg_kw)
            return self

        if number is not None:
            n_ticks = int(number)
            if n_ticks < 1:
                raise ValueError(f"number must be >= 1, got {n_ticks}")
            self._tick_number = n_ticks
            span_deg = self._estimate_axis_span_deg()
            if span_deg is not None and span_deg > 0.0:
                self._configure(**{key: float(span_deg / max(n_ticks, 1))})
            return self

        return self

    def _estimate_axis_span_deg(self) -> float | None:
        """Estimate the world coordinate span (degrees) along this axis using the WCS transform."""
        try:
            bridge = axes_bridge(self._axes)
            spec = bridge.spec_meta()
            ax_entry = None
            for item in spec.get("axes", ()):
                if int(item.get("id", -1)) == self._axes._id:
                    ax_entry = item
                    break
            if not isinstance(ax_entry, dict):
                return None
            proj = ax_entry.get("projection")
            if not isinstance(proj, dict) or "Wcs" not in proj:
                return None
            wcs = proj["Wcs"]
            nx = float(wcs.get("naxis1") or 100.0)
            ny = float(wcs.get("naxis2") or 100.0)
            cfg = ax_entry.get("config") or {}
            xlim = cfg.get("xlim")
            ylim = cfg.get("ylim")
            x0, x1 = (
                (float(xlim[0]), float(xlim[1])) if xlim else (0.0, max(nx - 1.0, 1.0))
            )
            y0, y1 = (
                (float(ylim[0]), float(ylim[1])) if ylim else (0.0, max(ny - 1.0, 1.0))
            )
            xs = np.linspace(x0, x1, 9)
            ys = np.linspace(y0, y1, 9)
            gx, gy = np.meshgrid(xs, ys)
            frame_arg = None
            if self._overlay_idx is not None:
                overlays = wcs.get("overlays") or []
                if 0 <= self._overlay_idx < len(overlays):
                    frame_arg = overlays[self._overlay_idx].get("frame")
            lon, lat = bridge.wcs_pixel_to_world_batch(
                np.ascontiguousarray(gx.ravel(), dtype=np.float64),
                np.ascontiguousarray(gy.ravel(), dtype=np.float64),
                frame=frame_arg,
            )
            arr = np.asarray(lon if self._axis_index == 0 else lat, dtype=np.float64)
            arr = arr[np.isfinite(arr)]
            if arr.size < 2:
                return None
            if self._axis_index == 0:
                # Handle 0/360 longitude wrap by checking both raw span and shifted span
                raw_span = float(np.max(arr) - np.min(arr))
                shifted = (arr + 180.0) % 360.0
                shift_span = float(np.max(shifted) - np.min(shifted))
                span = min(raw_span, shift_span)
            else:
                span = float(np.max(arr) - np.min(arr))
            return span if span > 1e-9 else None
        except (
            AttributeError,
            IndexError,
            KeyError,
            RuntimeError,
            TypeError,
            ValueError,
        ) as exc:
            _LOGGER.debug("Failed to estimate WCS coordinate span: %s", exc)
            return None

    def set_ticklabel_visible(self, visible: bool = True) -> WcsAxisCoord:
        """Show or hide tick labels along this coordinate axis.

        Parameters
        ----------
        visible : bool, default True
            When ``True``, draw coordinate tick labels; when ``False``, hide them.

        Returns
        -------
        WcsAxisCoord
            ``self`` for method chaining.
        """
        if self._overlay_idx is None:
            key = (
                "ticklabel_visible_lon"
                if self._axis_index == 0
                else "ticklabel_visible_lat"
            )
            self._configure(**{key: bool(visible)})
        else:
            key = "show_top_ticks" if self._axis_index == 0 else "show_right_ticks"
            self._configure(**{key: bool(visible)})
        return self

    def set_ticklabel_position(self, position: str) -> WcsAxisCoord:
        """Set tick label spine position (e.g. ``'b'``, ``'t'``, ``'l'``, ``'r'``, ``'bt'``, ``'lr'``).

        Parameters
        ----------
        position : str
            Combination of spine characters (``'b'``, ``'t'``, ``'l'``, ``'r'``) specifying
            where coordinate tick labels are placed.

        Returns
        -------
        WcsAxisCoord
            ``self`` for method chaining.
        """
        pos = str(position).strip().lower()
        if self._overlay_idx is None:
            key = (
                "ticklabel_position_lon"
                if self._axis_index == 0
                else "ticklabel_position_lat"
            )
            self._configure(**{key: pos})
        else:
            if self._axis_index == 0:
                self._configure(show_top_ticks=("t" in pos))
            else:
                self._configure(show_right_ticks=("r" in pos))
        return self

    def __repr__(self) -> str:
        kind = "lon" if self._axis_index == 0 else "lat"
        if self._overlay_idx is None:
            return f"WcsAxisCoord(axes_id={self._axes._id}, axis={kind!r})"
        return f"WcsAxisCoord(axes_id={self._axes._id}, overlay={self._overlay_idx}, axis={kind!r})"


class WcsCoordsProxy:
    """Drop-in proxy for Astropy `WCSAxes.coords`."""

    def __init__(self, axes: Axes | _AxesMixinHost) -> None:
        self._axes = axes
        self._lon = WcsAxisCoord(axes, 0)
        self._lat = WcsAxisCoord(axes, 1)

    def __getitem__(self, key: int | str) -> WcsAxisCoord:
        idx = _resolve_coord_index(key)
        return self._lon if idx == 0 else self._lat

    def grid(
        self,
        draw_grid: bool = True,
        *,
        color: str | None = None,
        alpha: float | None = None,
        linestyle: str | None = None,
        ls: str | None = None,
        linewidth: float | None = None,
        lw: float | None = None,
    ) -> WcsCoordsProxy:
        """Enable, disable, and style the native WCS coordinate graticule.

        Parameters
        ----------
        draw_grid : bool, default True
            Toggle graticule line rendering on or off.
        color : str, optional
            Stroke color for graticule curves as a CSS/hex string.
        alpha : float, optional
            Opacity in ``[0, 1]`` for graticule curves.
        linestyle : str, optional
            Line dash style (``"-"``, ``"--"``, ``":"``, ``"-."``).
        ls : str, optional
            Shorthand alias for ``linestyle``.
        linewidth : float, optional
            Stroke width in points for graticule curves.
        lw : float, optional
            Shorthand alias for ``linewidth``.

        Returns
        -------
        WcsCoordsProxy
            ``self`` for method chaining.
        """
        eff_ls = linestyle if linestyle is not None else ls
        eff_lw = linewidth if linewidth is not None else lw
        axes_bridge(self._axes).configure_wcs(
            show_grid=bool(draw_grid),
            grid_color=color,
            grid_alpha=float(alpha) if alpha is not None else None,
            grid_linestyle=eff_ls,
            grid_linewidth=float(eff_lw) if eff_lw is not None else None,
        )
        return self

    def __repr__(self) -> str:
        return f"WcsCoordsProxy(axes_id={self._axes._id})"


class WcsOverlayProxy:
    """Drop-in proxy for Astropy `WCSAxes.get_coords_overlay(frame)`."""

    def __init__(
        self, axes: Axes | _AxesMixinHost, overlay_idx: int, frame: str
    ) -> None:
        self._axes = axes
        self._overlay_idx = int(overlay_idx)
        self.frame = str(frame)
        self._lon = WcsAxisCoord(axes, 0, overlay_idx=self._overlay_idx)
        self._lat = WcsAxisCoord(axes, 1, overlay_idx=self._overlay_idx)

    def __getitem__(self, key: int | str) -> WcsAxisCoord:
        idx = _resolve_coord_index(key)
        return self._lon if idx == 0 else self._lat

    def grid(
        self,
        draw_grid: bool = True,
        *,
        color: str | None = None,
        alpha: float | None = None,
        linestyle: str | None = None,
        ls: str | None = None,
        linewidth: float | None = None,
        lw: float | None = None,
    ) -> WcsOverlayProxy:
        """Enable, disable, and style this coordinate overlay graticule.

        Parameters
        ----------
        draw_grid : bool, default True
            Toggle overlay graticule rendering on or off.
        color : str, optional
            Stroke color for overlay graticule curves as a CSS/hex string.
        alpha : float, optional
            Opacity in ``[0, 1]`` for overlay graticule curves.
        linestyle : str, optional
            Line dash style (``"-"``, ``"--"``, ``":"``, ``"-."``).
        ls : str, optional
            Shorthand alias for ``linestyle``.
        linewidth : float, optional
            Stroke width in points for overlay graticule curves.
        lw : float, optional
            Shorthand alias for ``linewidth``.

        Returns
        -------
        WcsOverlayProxy
            ``self`` for method chaining.
        """
        eff_ls = linestyle if linestyle is not None else ls
        eff_lw = linewidth if linewidth is not None else lw
        axes_bridge(self._axes).configure_wcs_overlay(
            self._overlay_idx,
            show_grid=bool(draw_grid),
            grid_color=color,
            grid_alpha=float(alpha) if alpha is not None else None,
            grid_linestyle=eff_ls,
            grid_linewidth=float(eff_lw) if eff_lw is not None else None,
        )
        return self

    def __repr__(self) -> str:
        return (
            f"WcsOverlayProxy(axes_id={self._axes._id}, "
            f"overlay_idx={self._overlay_idx}, frame={self.frame!r})"
        )


def transform_xy_for_wcs(
    axes: Axes | _AxesMixinHost,
    x: ArrayLike,
    y: ArrayLike | None,
    transform: TransformLike | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Transform ``(x, y)`` (or a ``SkyCoord``) from a world WCS frame into pixel coordinates.

    Parameters
    ----------
    axes : Axes
        Host Plotato axes configured with a WCS celestial projection.
    x : float, array-like, Quantity, or SkyCoord
        World longitude/RA values in degrees (or a ``SkyCoord`` carrying both coordinates).
    y : float, array-like, Quantity, or None
        World latitude/Dec values in degrees (may be ``None`` when ``x`` is a ``SkyCoord``).
    transform : WcsTransform or str
        Target celestial frame token (e.g. ``ax.get_transform("world")`` or ``"galactic"``).

    Returns
    -------
    tuple of (numpy.ndarray, numpy.ndarray)
        1D float64 pixel coordinate arrays ``(px, py)``.
    """
    tok = (
        transform
        if isinstance(transform, WcsTransform)
        else WcsTransform(axes, str(transform))
    )
    if _is_skycoord(x):
        return tok.world_to_pixel(x)
    return tok.world_to_pixel(x, y)


__all__ = [
    "WcsCoordsProxy",
    "WcsAxisCoord",
    "WcsOverlayProxy",
    "WcsTransform",
    "_to_deg",
    "_to_deg_array",
    "_is_skycoord",
    "_is_wcs_transform",
    "_extract_skycoord_lonlat",
    "transform_xy_for_wcs",
]
