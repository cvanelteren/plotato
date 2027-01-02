"""Axis, gridliner, geo formatter, and external context proxies for Plotato Axes."""

from __future__ import annotations

import logging

import math
from typing import TYPE_CHECKING, Any
from ._typing import FormatterLike, LocatorLike
from ._typing import ArrayLike, LabelLike
import numpy as np

if TYPE_CHECKING:
    from .axes import Axes
from ._axes_helpers_bbox import _Bbox
from ._axes_helpers_proxies import _AxisLabelProxy, _TickLabelProxy

_LOGGER = logging.getLogger("plotato")


class _GeoFormatterProxy:
    """Lightweight DMS geographic coordinate formatter proxy for `gridlines_major.xformatter/yformatter`."""

    def __init__(self, axis: str = "lon", dms: bool = True) -> None:
        self._axis = axis
        self._dms = bool(dms)
        self._minute_symbol = "\u2032"
        self._second_symbol = "\u2033"

    def __call__(self, x: float | int | ArrayLike, pos: Any = None) -> str:
        val = (
            float(x)
            if isinstance(x, (int, float, np.number))
            else float(np.asarray(x, dtype=np.float64).ravel()[0])
        )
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
        self.xformatter: object = _GeoFormatterProxy("lon", dms=True)
        self.yformatter: object = _GeoFormatterProxy("lat", dms=True)
        self.xlabel_style: dict[str, object] = {}
        self.ylabel_style: dict[str, object] = {}
        self.xlocator: object = None
        self.ylocator: object = None


class _GeoModuleProxy:
    """Lightweight proxy exposed as `plotato.axes.geo` for `uplt.axes.geo.ccrs.*` compatibility."""

    @property
    def ccrs(self) -> object:
        try:
            import cartopy.crs as _ccrs

            return _ccrs
        except ImportError:

            class _FallbackCCRS:
                def __getattr__(self, name: str) -> object:
                    return lambda *a, **kw: name.lower()

            return _FallbackCCRS()


class _ExternalContext:
    """Context manager returned by `ax.external()`, matching UltraPlot's external-mode context."""

    def __init__(self, ax: Axes) -> None:
        self._ax = ax
        self._prev = False

    def __enter__(self) -> Axes:
        self._prev = self._ax._external
        self._ax._external = True
        return self._ax

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        self._ax._external = self._prev


class _AxisProxy:
    """Lightweight Matplotlib-compatible `ax.xaxis` / `ax.yaxis` proxy."""

    def __init__(self, ax: Axes, which: str) -> None:
        self._ax = ax
        self._which = which  # "x" or "y"
        self._ticks_position = "bottom" if which == "x" else "left"
        self._label_position = "bottom" if which == "x" else "left"
        self._major_locator: object = None
        self._minor_locator: object = None
        self._major_formatter: object = None
        self._minor_formatter: object = None
        self._units: object = None
        self._scale: str = "linear"
        self.converter: object = None
        self._cat_map: dict[str, int] = {}
        self._label_proxy = _AxisLabelProxy(ax, which)

    def get_label(self) -> _AxisLabelProxy:
        return self._label_proxy

    def grid(
        self, visible: bool | None = None, which: str = "major", **kwargs: object
    ) -> None:
        self._ax.grid(visible=visible, which=which, axis=self._which, **kwargs)

    def set_ticks(
        self,
        ticks: LocatorLike,
        labels: LabelLike | None = None,
        *,
        minor: bool = False,
        **kwargs: object,
    ) -> list[object]:
        tick_list = (
            np.asarray(ticks, dtype=np.float64).ravel().tolist()
            if ticks is not None
            else []
        )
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

            def get_window_extent(self, renderer: object = None) -> _Bbox:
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
            def __init__(self, val: object, lbl: str) -> None:
                self._val = val
                self.label1 = _TickLabelProxy(lbl)
                self.label2 = _TickLabelProxy(lbl)

            def get_loc(self) -> object:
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
        self, labels: LabelLike, *, minor: bool = False, **kwargs: object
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

    def update_units(self, x: ArrayLike) -> bool:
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
        except (AttributeError, TypeError, ValueError) as _exc:
            _LOGGER.debug(
                "_axes_helpers_axis_proxy.update_units: suppressed %s: %s",
                type(_exc).__name__,
                _exc,
            )
        return True

    def convert_units(self, x: object) -> object:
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
        except (AttributeError, TypeError, ValueError) as _exc:
            _LOGGER.debug(
                "_axes_helpers_axis_proxy.convert_units: suppressed %s: %s",
                type(_exc).__name__,
                _exc,
            )
        return x

    def have_units(self) -> bool:
        return self._units is not None

    def set_units(self, u: ArrayLike) -> None:
        self._units = u

    def get_units(self) -> object:
        return self._units

    def get_scale(self) -> str:
        return self._scale

    def set_scale(self, value: str, **kwargs: object) -> None:
        self._scale = str(value)
        if self._which == "x":
            self._ax.format(xscale=value)
        else:
            self._ax.format(yscale=value)

    def get_major_locator(self) -> object:
        return self._major_locator

    def get_minor_locator(self) -> object:
        return self._minor_locator

    def get_major_formatter(self) -> object:
        return self._major_formatter

    def get_minor_formatter(self) -> object:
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

    def get_transform(self) -> object:
        class _IdentityAxisTransform:
            def transform(self, values: ArrayLike) -> Any:
                try:
                    return np.asarray(values, dtype=np.float64)
                except (ValueError, TypeError):
                    return np.asarray(values)

            def inverted(self) -> Any:
                return self

        return _IdentityAxisTransform()

    def set_major_locator(self, locator: LocatorLike) -> None:
        self._major_locator = locator
        if self._which == "x":
            self._ax.format(xlocator=locator)
        else:
            self._ax.format(ylocator=locator)

    def set_minor_locator(self, locator: LocatorLike) -> None:
        self._minor_locator = locator
        if self._which == "x":
            self._ax.format(xminorlocator=locator)
        else:
            self._ax.format(yminorlocator=locator)

    def set_major_formatter(self, formatter: FormatterLike) -> None:
        self._major_formatter = formatter
        if self._which == "x":
            self._ax.format(xformatter=formatter)
        else:
            self._ax.format(yformatter=formatter)

    def set_minor_formatter(self, formatter: FormatterLike) -> None:
        self._minor_formatter = formatter

    def get_label_text(self) -> str:
        return self._ax.get_xlabel() if self._which == "x" else self._ax.get_ylabel()

    def set_label_text(self, label: str, **kwargs: object) -> None:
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
        pos = str(position).strip().lower()
        self._label_position = pos
        if self._which == "x":
            if pos not in ("bottom", "top"):
                raise ValueError(
                    f"xaxis label position must be 'bottom' or 'top', got {position!r}"
                )
            self._ax._handle.format_axes(self._ax._id, xlabel_loc=pos)
        else:
            if pos not in ("left", "right"):
                raise ValueError(
                    f"yaxis label position must be 'left' or 'right', got {position!r}"
                )
            self._ax._handle.format_axes(self._ax._id, ylabel_loc=pos)

    def get_label_position(self) -> str:
        return self._label_position
