"""Drop-in Astropy `WCSAxes` proxy objects and unit/coordinate helpers for MegaPlot."""

from __future__ import annotations

from typing import Any

import numpy as np

_WORLD_TRANSFORM_FRAMES: frozenset[str] = frozenset(
    {"world", "galactic", "icrs", "fk5", "fk4", "ecliptic", "barycentrictrueecliptic"}
)

_LON_KEYS: frozenset[str] = frozenset({"0", "ra", "lon", "glon", "l", "elon", "x", "lng"})
_LAT_KEYS: frozenset[str] = frozenset({"1", "dec", "lat", "glat", "b", "elat", "y"})


def _to_deg(val: Any) -> float | None:
    """Convert an `astropy.units.Quantity` or plain float degrees value to a Python `float`."""
    if val is None:
        return None
    if hasattr(val, "to_value") and callable(val.to_value):
        return float(val.to_value("deg"))
    return float(val)


def _to_deg_array(val: Any) -> np.ndarray:
    """Convert a scalar/sequence/`Quantity` into a contiguous 1D `float64` array of degrees."""
    if hasattr(val, "to_value") and callable(val.to_value):
        arr = np.asarray(val.to_value("deg"), dtype=np.float64)
    else:
        arr = np.asarray(val, dtype=np.float64)
    return np.ascontiguousarray(arr.ravel(), dtype=np.float64)


def _is_skycoord(obj: Any) -> bool:
    return (
        obj is not None
        and hasattr(obj, "spherical")
        and hasattr(obj, "frame")
        and hasattr(obj, "transform_to")
    )


def _extract_skycoord_lonlat(coord: Any, target_frame: str | None = None) -> tuple[np.ndarray, np.ndarray, str]:
    """Extract contiguous `(lon_deg, lat_deg, frame_name)` arrays from a duck-typed `SkyCoord`."""
    active = coord
    frame_name = str(getattr(getattr(coord, "frame", None), "name", "icrs")).lower()
    if target_frame is not None:
        tf = target_frame.strip().lower()
        if tf not in ("world", "", frame_name):
            active = coord.transform_to(tf)
            frame_name = tf
    sph = active.spherical
    lon = np.ascontiguousarray(np.asarray(sph.lon.deg, dtype=np.float64).ravel(), dtype=np.float64)
    lat = np.ascontiguousarray(np.asarray(sph.lat.deg, dtype=np.float64).ravel(), dtype=np.float64)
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


def _normalize_frame_token(frame: str | WcsTransform) -> str:
    if isinstance(frame, WcsTransform):
        return frame.frame
    return str(frame).strip()


def _is_wcs_transform(transform: Any) -> bool:
    if isinstance(transform, WcsTransform):
        return True
    if isinstance(transform, str):
        return transform.strip().lower() in _WORLD_TRANSFORM_FRAMES
    return False


class WcsTransform:
    """Coordinate transform token returned by `ax.get_transform(frame)`."""

    def __init__(self, axes: Any, frame: str = "world") -> None:
        self._axes = axes
        self.frame = str(frame).strip()

    @property
    def frame_arg(self) -> str | None:
        low = self.frame.lower()
        if low in ("", "world"):
            return getattr(self._axes, "_wcs_frame", None)
        return self.frame.upper()

    def world_to_pixel(self, lon: Any, lat: Any = None) -> tuple[np.ndarray, np.ndarray]:
        """Batch-transform world `(lon, lat)` degrees (or a `SkyCoord`) into pixel `(px, py)`."""
        if _is_skycoord(lon):
            lon_arr, lat_arr, resolved_frame = _extract_skycoord_lonlat(lon, self.frame_arg)
            frame_arg = resolved_frame
        else:
            if lat is None:
                raise ValueError("world_to_pixel requires both lon and lat unless given a SkyCoord")
            lon_arr = _to_deg_array(lon)
            lat_arr = _to_deg_array(lat)
            frame_arg = self.frame_arg
        px, py = self._axes._handle.wcs_world_to_pixel_batch(
            self._axes._id, lon_arr, lat_arr, frame=frame_arg
        )
        return np.asarray(px, dtype=np.float64), np.asarray(py, dtype=np.float64)

    def pixel_to_world(self, px: Any, py: Any) -> tuple[np.ndarray, np.ndarray]:
        """Batch-transform pixel `(px, py)` coordinates into world `(lon, lat)` degrees."""
        px_arr = np.ascontiguousarray(np.asarray(px, dtype=np.float64).ravel(), dtype=np.float64)
        py_arr = np.ascontiguousarray(np.asarray(py, dtype=np.float64).ravel(), dtype=np.float64)
        lon, lat = self._axes._handle.wcs_pixel_to_world_batch(
            self._axes._id, px_arr, py_arr, frame=self.frame_arg
        )
        return np.asarray(lon, dtype=np.float64), np.asarray(lat, dtype=np.float64)

    def __repr__(self) -> str:
        return f"WcsTransform(axes_id={self._axes._id}, frame={self.frame!r})"


class WcsAxisCoord:
    """Proxy for a single WCS axis coordinate (`ax.coords[0]` / `ax.coords['ra']`)."""

    def __init__(self, axes: Any, axis_index: int, overlay_idx: int | None = None) -> None:
        self._axes = axes
        self._axis_index = int(axis_index)
        self._overlay_idx = overlay_idx

    def _configure(self, **kwargs: Any) -> None:
        if self._overlay_idx is None:
            self._axes._handle.configure_wcs(self._axes._id, **kwargs)
        else:
            self._axes._handle.configure_wcs_overlay(
                self._axes._id, self._overlay_idx, **kwargs
            )

    def set_axislabel(self, label: str, **kwargs: Any) -> WcsAxisCoord:
        """Set the coordinate axis label."""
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
        """Set the tick label format specifier (e.g. `'hh:mm:ss'`, `'dd:mm'`, `'d.dd'`)."""
        key = "formatter_lon" if self._axis_index == 0 else "formatter_lat"
        self._configure(**{key: str(formatter)})
        return self

    def set_ticks(self, spacing: Any = None, **kwargs: Any) -> WcsAxisCoord:
        """Configure tick spacing in degrees or as an `astropy.units.Quantity`."""
        del kwargs
        if spacing is not None:
            spacing_deg = _to_deg(spacing)
            key = "spacing_lon_deg" if self._axis_index == 0 else "spacing_lat_deg"
            self._configure(**{key: spacing_deg})
        return self

    def set_ticklabel_visible(self, visible: bool = True) -> WcsAxisCoord:
        """Show or hide tick labels along this coordinate axis."""
        if self._overlay_idx is None:
            key = "ticklabel_visible_lon" if self._axis_index == 0 else "ticklabel_visible_lat"
            self._configure(**{key: bool(visible)})
        else:
            key = "show_top_ticks" if self._axis_index == 0 else "show_right_ticks"
            self._configure(**{key: bool(visible)})
        return self

    def set_ticklabel_position(self, position: str) -> WcsAxisCoord:
        """Toggle visibility hints for overlay tick label positions."""
        pos = str(position).strip().lower()
        if self._overlay_idx is not None:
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

    def __init__(self, axes: Any) -> None:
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
        """Enable/disable and style the native WCS coordinate graticule."""
        eff_ls = linestyle if linestyle is not None else ls
        eff_lw = linewidth if linewidth is not None else lw
        self._axes._handle.configure_wcs(
            self._axes._id,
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

    def __init__(self, axes: Any, overlay_idx: int, frame: str) -> None:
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
        """Enable/disable and style this coordinate overlay graticule."""
        eff_ls = linestyle if linestyle is not None else ls
        eff_lw = linewidth if linewidth is not None else lw
        self._axes._handle.configure_wcs_overlay(
            self._axes._id,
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
    axes: Any,
    x: Any,
    y: Any,
    transform: Any,
) -> tuple[np.ndarray, np.ndarray]:
    """Transform `(x, y)` (or `SkyCoord`) from a world WCS frame into pixel coordinates."""
    tok = transform if isinstance(transform, WcsTransform) else WcsTransform(axes, str(transform))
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
