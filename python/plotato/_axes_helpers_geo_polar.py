"""Geographic, polar, Taylor, locator, and array helpers for Plotato Axes."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any
from ._typing import LabelLike
import numpy as np
from .tickers import Formatter as _resolve_formatter
from .tickers import Locator as _resolve_locator

if TYPE_CHECKING:
    pass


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


def _normalize_geo_side_spec(val: object, *, is_lon: bool) -> tuple[bool, str]:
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
    labels: bool | LabelLike | None,
    lonlabels: bool | str | Sequence[bool] | None,
    latlabels: bool | str | Sequence[bool] | None,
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
    labels: LabelLike,
    lonlabels: bool | str | Sequence[bool],
    latlabels: bool | str | Sequence[bool],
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


def _parse_polar_rscale(val: object) -> bool | None:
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
    tick_fn = getattr(val, "tick_values", None)
    if callable(tick_fn):
        return [
            float(v) for v in np.asarray(tick_fn(-1.0, 1.0), dtype=np.float64).ravel()
        ]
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


def _prefix_alt_kwargs(kwargs: dict[str, object], axis: str) -> dict[str, Any]:
    """Translate UltraPlot `alty(**kw)` / `altx(**kw)` shorthand keys to `Axes.format` kwargs."""
    out: dict[str, object] = {}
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


def _extract_locator_spec(obj: object) -> tuple[Any, Any]:
    """Return `(rust_spec_or_None, resolved_locator_or_None)`."""
    if obj is None:
        return None, None
    if isinstance(obj, dict) and "kind" in obj:
        return obj, None
    if hasattr(obj, "to_plotato_spec"):
        spec = getattr(obj, "to_plotato_spec")()
        if spec is not None:
            return spec, obj
    if isinstance(obj, tuple) and len(obj) >= 1 and isinstance(obj[0], str):
        try:
            loc = _resolve_locator(*obj)
        except (AttributeError, KeyError, TypeError, ValueError):
            try:
                loc = _resolve_locator(obj[0])
            except (AttributeError, KeyError, TypeError, ValueError):
                return None, None
    else:
        try:
            loc = _resolve_locator(obj)
        except (AttributeError, KeyError, TypeError, ValueError):
            return None, None
    if hasattr(loc, "to_plotato_spec"):
        spec = loc.to_plotato_spec()
        if spec is not None:
            return spec, loc
    return None, loc


def _extract_formatter_spec(obj: object) -> tuple[Any, Any]:
    """Return `(rust_spec_or_None, resolved_formatter_or_None)`."""
    if obj is None:
        return None, None
    if isinstance(obj, dict) and "kind" in obj:
        return obj, None
    if hasattr(obj, "to_plotato_spec"):
        spec = getattr(obj, "to_plotato_spec")()
        if spec is not None:
            return spec, obj
    if isinstance(obj, tuple) and len(obj) >= 1 and isinstance(obj[0], str):
        try:
            fmt = _resolve_formatter(*obj)
        except (AttributeError, KeyError, TypeError, ValueError):
            try:
                fmt = _resolve_formatter(obj[0])
            except (AttributeError, KeyError, TypeError, ValueError):
                return None, None
    else:
        try:
            fmt = _resolve_formatter(obj)
        except (AttributeError, KeyError, TypeError, ValueError):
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
        exp_i = int(np.floor(np.log10(raw_step)))
        exp = 10.0**exp_i
        norm_step = raw_step / exp
        nice_steps = (1.0, 1.2, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0)
        best_step = min(nice_steps, key=lambda s: abs(s - norm_step)) * exp
        edge_lo = np.floor(lo / best_step + 1e-9) * best_step
        edge_hi = np.ceil(hi / best_step - 1e-9) * best_step
        n_bins = max(2, int(round((edge_hi - edge_lo) / best_step)))
        ndigits = max(0, 10 - exp_i)
        zero_tol = 1e-12 * best_step
        edges = [
            0.0 if abs(v) < zero_tol else round(v, ndigits)
            for v in (float(edge_lo + i * best_step) for i in range(n_bins + 1))
        ]
        if len(edges) >= 2 and all(
            edges[i] < edges[i + 1] for i in range(len(edges) - 1)
        ):
            return edges
    return np.linspace(lo, hi, n + 1).tolist()


def _parse_std_spec(
    spec: object, default_pair: tuple[float, float]
) -> tuple[float, float]:
    if spec is True:
        return default_pair
    if isinstance(spec, (tuple, list, np.ndarray)) and len(spec) == 2:
        return (float(spec[0]), float(spec[1]))
    s = abs(float(np.asarray(spec, dtype=np.float64)))
    return (-s, s)


def _parse_pctile_spec(
    spec: object, default_pair: tuple[float, float]
) -> tuple[float, float]:
    if spec is True:
        return default_pair
    if isinstance(spec, (tuple, list, np.ndarray)) and len(spec) == 2:
        return (float(spec[0]), float(spec[1]))
    p = float(np.asarray(spec, dtype=np.float64))
    tail = max(0.0, (100.0 - p) * 0.5)
    return (tail, 100.0 - tail)
