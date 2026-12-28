"""Color-track parsing/rendering, tick resolution, and cell annotation helpers."""

from __future__ import annotations

import logging

from collections.abc import Callable, Mapping, Sequence
from typing import Any, Literal

import numpy as np

from ..axes import Axes, Mappable
from ..colors import Colormap, contrasting_text_color, parse_color_rgba, to_hex
from ..data import _is_pandas_dataframe, _is_polars_dataframe, _is_polars_series
from ..patches import Rectangle
from ._clustermap_data import (
    _DEFAULT_CATEGORY_PALETTE,
    _MISSING_TRACK_COLOR,
    _ColorTrack,
)
from ._common import (
    is_missing,
    is_pandas_series,
    unwrap_container,
)

_LOGGER = logging.getLogger("plotato")


def _render_color_tracks(
    ax: Axes,
    tracks: list[_ColorTrack],
    order: list[int],
    n_items: int,
    edgecolor: str,
    *,
    is_row: bool,
) -> dict[str, dict[Any, str]]:
    """Render aligned row or column color tracks and return categorical palettes."""
    palettes: dict[str, dict[object, str]] = {}
    n_tracks = len(tracks)
    lw = 0.35 if str(edgecolor).strip().lower() not in ("none", "") else 0.0
    for t_idx, track in enumerate(tracks):
        if track.palette is not None:
            palettes[track.name or f"track_{t_idx}"] = dict(track.palette)
        for disp_idx, orig_idx in enumerate(order):
            xy = (
                (float(t_idx), float(disp_idx) - 0.5)
                if is_row
                else (float(disp_idx) - 0.5, float(t_idx))
            )
            ax.add_patch(
                Rectangle(
                    xy,
                    1.0,
                    1.0,
                    facecolor=track.colors[orig_idx],
                    edgecolor=edgecolor,
                    linewidth=lw,
                )
            )

    has_labels = any(t.name is not None for t in tracks)
    track_ticks = [float(i) + 0.5 for i in range(n_tracks)] if has_labels else []
    track_lbls = [t.name or "" for t in tracks] if has_labels else []
    fmt_kw = {
        "xlim": (0.0, float(n_tracks)) if is_row else (-0.5, float(n_items) - 0.5),
        "ylim": (-0.5, float(n_items) - 0.5) if is_row else (0.0, float(n_tracks)),
        "invert_y": True,
        "xmargin": 0.0,
        "ymargin": 0.0,
        "spines": "none",
        "xgrid": False,
        "ygrid": False,
        "xminor": False,
        "yminor": False,
        "xticks": track_ticks if is_row else [],
        "xticklabels": track_lbls if is_row else [],
        "yticks": [] if is_row else track_ticks,
        "yticklabels": [] if is_row else track_lbls,
    }
    if has_labels and is_row:
        fmt_kw["xrotation"] = 90.0
    elif has_labels:
        fmt_kw["ytickloc"] = "right"
    ax.format(**fmt_kw)
    return palettes


def _coerce_rgb_tuple_to_hex(val: object) -> str | None:
    if isinstance(val, (str, bytes)) or not isinstance(val, (tuple, list, np.ndarray)):
        return None
    try:
        arr = np.asarray(val, dtype=np.float64).ravel()
    except (TypeError, ValueError):
        return None
    if arr.size not in (3, 4) or not np.all(np.isfinite(arr)) or np.any(arr < 0.0):
        return None
    if np.max(arr) > 1.0:
        if np.max(arr) <= 255.0:
            arr = arr / 255.0
        else:
            return None
    rgba = (
        float(arr[0]),
        float(arr[1]),
        float(arr[2]),
        float(arr[3]) if arr.size == 4 else 1.0,
    )
    return to_hex(rgba, keep_alpha=arr.size == 4 and rgba[3] < 1.0)


def _try_parse_color(val: object) -> str | None:
    if is_missing(val):
        return _MISSING_TRACK_COLOR
    rgb_hex = _coerce_rgb_tuple_to_hex(val)
    if rgb_hex is not None:
        return rgb_hex
    if isinstance(val, str) and (s := val.strip()):
        try:
            rgba = parse_color_rgba(s)
            return to_hex(rgba, keep_alpha=rgba[3] < 1.0)
        except (KeyError, TypeError, ValueError):
            return None
    return None


def _coerce_single_color_track(
    raw_values: Sequence[object],
    expected_len: int,
    name: str | None,
    axis_label: str,
) -> _ColorTrack:
    vals = list(raw_values)
    if len(vals) != expected_len:
        raise ValueError(
            f"{axis_label} track{f' {name!r}' if name else ''} length ({len(vals)}) "
            f"does not match matrix {axis_label.split('_')[0]} count ({expected_len})"
        )

    parsed: list[str] = []
    for v in vals:
        c = _try_parse_color(v)
        if c is None:
            break
        parsed.append(c)
    else:
        return _ColorTrack(name=name, colors=parsed, palette=None)

    palette: dict[object, str] = {}
    colors_out: list[str] = []
    for v in vals:
        if is_missing(v):
            colors_out.append(_MISSING_TRACK_COLOR)
            continue
        key = v.item() if isinstance(v, np.generic) else v
        if key not in palette:
            palette[key] = _DEFAULT_CATEGORY_PALETTE[
                len(palette) % len(_DEFAULT_CATEGORY_PALETTE)
            ]
        colors_out.append(palette[key])
    return _ColorTrack(name=name, colors=colors_out, palette=palette)


def _align_pandas_by_index(
    obj: Any, index_keys: Sequence[object] | None, expected_len: int
) -> Any:
    if index_keys is None or not hasattr(obj, "reindex"):
        return obj
    try:
        obj_index = list(obj.index)
        if len(obj_index) == expected_len and obj_index == index_keys:
            return obj
        if set(index_keys).issubset(set(obj_index)):
            return obj.reindex(index_keys)
    except (AttributeError, KeyError, TypeError, ValueError) as _exc:
        _LOGGER.debug(
            "_clustermap_tracks._align_pandas_by_index: suppressed %s: %s",
            type(_exc).__name__,
            _exc,
        )
    return obj


def _series_to_track(
    item: Any,
    expected_len: int,
    index_keys: Sequence[object] | None,
    axis_label: str,
    explicit_name: str | None = None,
) -> _ColorTrack:
    if is_pandas_series(item):
        aligned = _align_pandas_by_index(item, index_keys, expected_len)
        name = explicit_name or (str(aligned.name) if aligned.name else None)
        return _coerce_single_color_track(
            aligned.tolist(), expected_len, name, axis_label
        )
    if _is_polars_series(item):
        name = explicit_name or (
            str(item.name) if getattr(item, "name", None) else None
        )
        return _coerce_single_color_track(
            item.to_list(), expected_len, name, axis_label
        )
    vals = item.tolist() if isinstance(item, np.ndarray) else list(item)
    return _coerce_single_color_track(vals, expected_len, explicit_name, axis_label)


def _parse_color_tracks(
    spec: Any,
    expected_len: int,
    index_keys: Sequence[object] | None,
    explicit_labels: Sequence[str] | None,
    axis_label: str,
) -> list[_ColorTrack]:
    """Normalize ``row_colors`` or ``col_colors`` into a list of aligned color tracks."""
    if spec is None:
        return []
    spec = unwrap_container(spec, unwrap_pint=False)
    tracks: list[_ColorTrack] = []

    if _is_pandas_dataframe(spec):
        aligned = _align_pandas_by_index(spec, index_keys, expected_len)
        tracks = [
            _coerce_single_color_track(
                aligned[col].tolist(), expected_len, str(col), axis_label
            )
            for col in aligned.columns
        ]
    elif is_pandas_series(spec) or _is_polars_series(spec):
        tracks = [_series_to_track(spec, expected_len, index_keys, axis_label)]
    elif _is_polars_dataframe(spec):
        tracks = [
            _coerce_single_color_track(
                spec.get_column(col).to_list(), expected_len, str(col), axis_label
            )
            for col in spec.columns
        ]
    elif isinstance(spec, Mapping):
        tracks = [
            _series_to_track(v, expected_len, index_keys, axis_label, str(k))
            for k, v in spec.items()
        ]
    elif isinstance(spec, np.ndarray):
        if spec.ndim == 1:
            tracks = [
                _coerce_single_color_track(
                    spec.tolist(), expected_len, None, axis_label
                )
            ]
        elif spec.ndim == 2:
            if (
                spec.shape[0] == expected_len
                and spec.shape[1] in (3, 4)
                and np.issubdtype(spec.dtype, np.number)
            ):
                tracks = [
                    _coerce_single_color_track(
                        [tuple(row) for row in spec], expected_len, None, axis_label
                    )
                ]
            elif spec.shape[0] == expected_len and spec.shape[1] != expected_len:
                tracks = [
                    _coerce_single_color_track(
                        spec[:, t].tolist(), expected_len, None, axis_label
                    )
                    for t in range(spec.shape[1])
                ]
            elif spec.shape[1] == expected_len:
                tracks = [
                    _coerce_single_color_track(
                        spec[t, :].tolist(), expected_len, None, axis_label
                    )
                    for t in range(spec.shape[0])
                ]
            else:
                raise ValueError(
                    f"{axis_label} 2D array with shape {spec.shape} does not match length {expected_len}"
                )
        else:
            raise ValueError(f"{axis_label} must be 1D or 2D, got {spec.ndim}D array")
    elif isinstance(spec, Sequence) and not isinstance(spec, (str, bytes)):
        items = list(spec)
        if not items:
            return []
        first = items[0]
        is_multi = (
            is_pandas_series(first)
            or _is_polars_series(first)
            or (
                isinstance(first, (list, tuple, np.ndarray))
                and not (
                    _coerce_rgb_tuple_to_hex(first) is not None
                    and len(items) == expected_len
                )
                and len(first) == expected_len
            )
        )
        tracks = (
            [
                _series_to_track(item, expected_len, index_keys, axis_label)
                for item in items
            ]
            if is_multi
            else [_coerce_single_color_track(items, expected_len, None, axis_label)]
        )
    else:
        raise TypeError(
            f"{axis_label} must be a sequence, mapping, array, Series, or DataFrame; "
            f"got {type(spec).__name__}"
        )

    if explicit_labels is not None:
        label_list = [str(lbl) for lbl in explicit_labels]
        if len(label_list) != len(tracks):
            raise ValueError(
                f"Expected {len(tracks)} track labels for {axis_label}, got {len(label_list)}"
            )
        for track, lbl in zip(tracks, label_list):
            track.name = lbl

    return tracks


def _parse_ratio_pair(
    ratio: float | tuple[float, float], name: str
) -> tuple[float, float]:
    if isinstance(ratio, (tuple, list)):
        if len(ratio) != 2:
            raise ValueError(
                f"{name} must be a float or 2-tuple (row, col), got {ratio!r}"
            )
        r0, r1 = float(ratio[0]), float(ratio[1])
    else:
        r0 = r1 = float(ratio)
    if (not np.isfinite(r0)) or (not np.isfinite(r1)) or r0 <= 0.0 or r1 <= 0.0:
        raise ValueError(f"{name} values must be finite and positive, got {ratio!r}")
    return (r0, r1)


def _resolve_ticks(
    spec: bool | int | Sequence[str] | Literal["auto"],
    default_labels: list[str],
    order: list[int],
    axis_name: str,
    auto_max_ticks: int = 40,
) -> tuple[list[int], list[str]]:
    n = len(order)
    if spec is False:
        return ([], [])
    if isinstance(spec, Sequence) and not isinstance(spec, (str, bytes)):
        custom = [str(v) for v in spec]
        if len(custom) != n:
            raise ValueError(
                f"{axis_name} length ({len(custom)}) must match axis size ({n})"
            )
        return (list(range(n)), [custom[i] for i in order])

    ordered_labels = [default_labels[i] for i in order]
    if spec is True:
        return (list(range(n)), ordered_labels)
    if isinstance(spec, (int, np.integer)) and not isinstance(spec, bool):
        step = int(spec)
        if step < 1:
            raise ValueError(f"{axis_name} integer step must be >= 1, got {step}")
        idx = list(range(0, n, step))
        return (idx, [ordered_labels[i] for i in idx])
    if isinstance(spec, str) and spec.strip().lower() == "auto":
        if n <= auto_max_ticks:
            return (list(range(n)), ordered_labels)
        step = max(1, int(np.ceil(n / 25.0)))
        idx = list(range(0, n, step))
        return (idx, [ordered_labels[i] for i in idx])
    raise ValueError(
        f"Invalid {axis_name} specification {spec!r}; expected 'auto', bool, int step, or sequence of labels"
    )


def _normalize_signed_zero_text(txt: str) -> str:
    """Strip negative sign from formatted zero strings like '-0.0', '-0.00', '-0', or '-0.0%'."""
    s = txt.strip()
    if len(s) >= 2 and s[0] in ("-", "\u2212"):
        body = s[1:]
        core = body.removesuffix("%")
        try:
            if float(core) == 0.0:
                return txt.replace(s[0], "", 1)
        except ValueError as _exc:
            _LOGGER.debug(
                "_clustermap_tracks._normalize_signed_zero_text: suppressed %s: %s",
                type(_exc).__name__,
                _exc,
            )
    return txt


def _make_annot_formatter(eff_fmt: object) -> Callable[[float], str]:
    """Build a cell-value formatter that prevents signed-zero outputs like '-0.0'."""
    from ..tickers import SimpleFormatter

    default_formatter = (
        SimpleFormatter(precision=2, zerotrim=True) if eff_fmt is None else None
    )

    def _fmt(val: float) -> str:
        v = 0.0 if val == 0.0 else float(val)
        if default_formatter is not None:
            txt = default_formatter(v)
        elif callable(eff_fmt):
            txt = str(eff_fmt(v))
        elif "%" in str(eff_fmt):
            txt = str(eff_fmt) % v
        else:
            txt = format(v, str(eff_fmt))
        return _normalize_signed_zero_text(txt)

    return _fmt


def _annotate_custom_2d(
    ax: Axes,
    labels_2d: np.ndarray,
    values_2d: np.ndarray,
    mappable: Mappable,
    *,
    alpha: float,
    fontsize: float,
    annot_kws: Mapping[str, Any] | None,
    mask_2d: np.ndarray | None = None,
) -> None:
    """Draw user-supplied per-cell string annotations with automatic contrast."""
    kw = dict(annot_kws) if annot_kws is not None else {}
    explicit_color = kw.pop("color", kw.pop("c", None))
    eff_fs = float(kw.pop("fontsize", kw.pop("size", fontsize)))
    eff_ha = str(kw.pop("ha", kw.pop("horizontalalignment", "center")))
    eff_va = str(kw.pop("va", kw.pop("verticalalignment", "center")))

    cm: Colormap | None = None
    if explicit_color is None:
        cm = ax._registered_cmaps.get(mappable.colormap) or Colormap(mappable.colormap)

    vmin, vmax = float(mappable.vmin), float(mappable.vmax)
    span = vmax - vmin
    nrows, ncols = labels_2d.shape
    for r in range(nrows):
        for c in range(ncols):
            if mask_2d is not None and bool(mask_2d[r, c]):
                continue
            raw = labels_2d[r, c]
            if is_missing(raw):
                continue
            txt = _normalize_signed_zero_text(
                str(
                    0.0 if isinstance(raw, (float, np.floating)) and raw == 0.0 else raw
                )
            )
            if not txt:
                continue
            if explicit_color is not None:
                txt_col = explicit_color
            else:
                val = float(values_2d[r, c])
                if cm is not None and np.isfinite(val):
                    t = (
                        (val - vmin) / span
                        if (np.isfinite(span) and span > 0.0)
                        else 0.5
                    )
                    rgba = cm.sample_rgba(float(np.clip(t, 0.0, 1.0)))
                    a_b = max(0.0, min(1.0, float(rgba[3]) * alpha))
                    txt_col = contrasting_text_color(
                        (
                            rgba[0] * a_b + (1.0 - a_b),
                            rgba[1] * a_b + (1.0 - a_b),
                            rgba[2] * a_b + (1.0 - a_b),
                        )
                    )
                else:
                    txt_col = "#111111"
            ax.text(
                float(c),
                float(r),
                txt,
                color=txt_col,
                fontsize=eff_fs,
                ha=eff_ha,
                va=eff_va,
                **kw,
            )
