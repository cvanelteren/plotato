"""Broken and split-scale axes wrapper for Plotato.

Provides :func:`broken_axes` and :class:`BrokenAxes`, wrapping Plotato's
pure-Rust multi-segment broken-axis engine (``configure_broken_axes``,
``split_xy_segments``, and ``compute_segment_ratios_py``) with automatic
data splitting, synchronized color cycling, and deduplicated legends.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, TypeAlias

import numpy as np

from .._plotato import compute_segment_ratios_py, split_xy_segments
from .._typing import BackendName, FigureFormatKwargs, LegendLoc, Unpack
from ..axes import (
    Axes,
    Mappable,
    _ArtistHandle,
    _ArtistList,
    _coerce_single_color,
    _parse_mpl_fmt,
    _to_float_array,
)
from ..colors import rgba_to_hex
from ..data import (
    coerce_coord_scalar,
    extract_1d_values,
    extract_grouped_hue,
    extract_xy,
    finite_runs,
    is_datetime_scalar,
    split_negpos_runs,
    to_numeric_or_categorical,
)
from ..figure import AxesGrid, Figure, subplots
from ..legends import _flatten_legend_handles
from ..rc import rc
from ._common import first_not_none

_DEFAULT_CYCLE_HEX = ("#0072b2", "#d55e00", "#009e73", "#cc79a7", "#f0e442", "#56b4e9")

_FIGURE_FORMAT_KEYS: frozenset[str] = frozenset(
    "suptitle figtitle suptitlesize suptitleweight suptitlepad suptitlecolor "
    "abc abcloc abc_loc abcborder abcbbox abcsize abcweight abccolor abcpad "
    "leftlabels rightlabels toplabels bottomlabels collabels rowlabels "
    "toplabelweight leftlabelweight rightlabelweight bottomlabelweight "
    "toplabelsize leftlabelsize rightlabelsize bottomlabelsize "
    "wspace hspace space left right top bottom outerpad innerpad panelpad "
    "includepanels align_row_titles theme dpi size_in figsize".split()
)
_HOST_ABC_KEYS: frozenset[str] = frozenset(
    {
        "abc",
        "abcloc",
        "abc_loc",
        "abcstyle",
        "abcborder",
        "abcbbox",
        "abcsize",
        "abcweight",
        "abccolor",
        "abcpad",
    }
)
_EMBEDDED_FORBIDDEN_FIGURE_KEYS: frozenset[str] = (
    _FIGURE_FORMAT_KEYS - _HOST_ABC_KEYS
) | frozenset(
    {
        "span",
        "spanx",
        "spany",
        "share",
        "sharex",
        "sharey",
        "refaspect",
        "refwidth",
        "refheight",
        "pad",
        "abc_title_pad",
        "axs",
    }
)
_CARTESIAN_PROJECTIONS: frozenset[str] = frozenset(
    {"cartesian2d", "cartesian", "2d", "twod", "rectilinear"}
)
_PHYSICAL_GAP_UNITS: tuple[str, ...] = ("pt", "in", "cm", "mm", "em", "px", "pc")
_MISSING = object()
_OUTER_LEGEND_LOCS: frozenset[str] = frozenset(
    {
        "b",
        "bottom",
        "t",
        "top",
        "l",
        "left",
        "r",
        "right",
        "outer bottom",
        "outer top",
        "outer left",
        "outer right",
    }
)
_Y_INTERIOR_TICK_KEYS = frozenset(
    {"yformatter", "yticklabels", "yticklen", "ytick_len_pt"}
)
_X_INTERIOR_TICK_KEYS = frozenset(
    {"xformatter", "xticklabels", "xticklen", "xtick_len_pt"}
)
_HOST_TITLE_KEYS = frozenset(
    {
        "title",
        "ltitle",
        "rtitle",
        "ultitle",
        "uctitle",
        "urtitle",
        "lltitle",
        "lctitle",
        "lrtitle",
        "titleloc",
        "titlepad",
        "titlesize",
        "titleweight",
        "titlecolor",
        "title_align",
    }
)
_CMAP_OPT_KEYS = (
    "cmap_kw",
    "vcenter",
    "norm",
    "norm_kw",
    "levels",
    "values",
    "discrete",
    "robust",
    "symmetric",
    "positive",
    "negative",
    "nozero",
    "extend",
)


@dataclass(frozen=True, slots=True)
class AxisSegment:
    """One contiguous numeric interval of a broken or split-scale axis.

    Attributes
    ----------
    lo : float
        Start bound of the axis segment (finite). May exceed ``hi`` to
        represent an inverted/descending segment.
    hi : float
        End bound of the axis segment (finite).
    weight : float or None, default None
        Optional positive relative width/height weight overriding automatic
        data-span proportional sizing.
    """

    lo: float
    hi: float
    weight: float | None = None

    def __post_init__(self) -> None:
        lo_f, hi_f = float(self.lo), float(self.hi)
        if not (math.isfinite(lo_f) and math.isfinite(hi_f)):
            raise ValueError(
                f"AxisSegment bounds must be finite, got ({self.lo!r}, {self.hi!r})"
            )
        object.__setattr__(self, "lo", lo_f)
        object.__setattr__(self, "hi", hi_f)
        if self.weight is not None:
            if isinstance(self.weight, bool):
                raise TypeError("AxisSegment weight must be a positive float, not bool")
            w_f = float(self.weight)
            if not (math.isfinite(w_f) and w_f > 0.0):
                raise ValueError(
                    f"AxisSegment weight must be finite and > 0, got {self.weight!r}"
                )
            object.__setattr__(self, "weight", w_f)

    @property
    def is_descending(self) -> bool:
        """Whether the segment runs in descending order (``lo > hi``)."""
        return self.lo > self.hi

    @property
    def bounds(self) -> tuple[float, float]:
        """Ordered ``(min(lo, hi), max(lo, hi))`` numeric interval bounds."""
        return (min(self.lo, self.hi), max(self.lo, self.hi))

    @property
    def midpoint(self) -> float:
        """Arithmetic midpoint ``0.5 * (lo + hi)`` of the segment."""
        return 0.5 * (self.lo + self.hi)

    @property
    def span(self) -> float:
        """Non-negative data span ``abs(hi - lo)`` of the segment."""
        return abs(self.hi - self.lo)

    def contains(self, value: float) -> bool:
        """Test whether a finite coordinate ``value`` lies within ``[min(lo, hi), max(lo, hi)]``.

        Parameters
        ----------
        value : float
            Numeric coordinate to test against the closed segment interval.

        Returns
        -------
        bool
            ``True`` if ``value`` is finite and lies inside ``self.bounds``,
            else ``False``.

        Examples
        --------
        >>> import plotato as plt
        >>> from plotato.sci_proj import AxisSegment, broken_axes
        >>> seg = AxisSegment(0.0, 12.0, weight=2.0)
        >>> inside = seg.contains(6.5)
        >>> bax = broken_axes(xlims=[seg, (88.0, 100.0)])
        >>> bax.format(xlabel="Retention time ($t$, min)", ylabel="Signal ($S$)")
        >>> bax.save("axis_segment_contains.svg")
        """
        if not math.isfinite(value):
            return False
        a, b = self.bounds
        return a <= value <= b

    def to_rust_tuple(self) -> tuple[float, float] | tuple[float, float, float]:
        r"""Serialize this segment to a ``(lo, hi)`` or ``(lo, hi, weight)`` tuple for Rust layout.

        Returns
        -------
        tuple of (float, float) or tuple of (float, float, float)
            2-tuple ``(lo, hi)`` when ``weight is None``, or 3-tuple
            ``(lo, hi, weight)`` when an explicit relative weight is set.

        Examples
        --------
        >>> import plotato as plt
        >>> from plotato.sci_proj import AxisSegment, broken_axes
        >>> seg_a = AxisSegment(0.0, 20.0, weight=1.5)
        >>> seg_b = AxisSegment(80.0, 100.0, weight=1.0)
        >>> bax = broken_axes(xlims=[seg_a.to_rust_tuple(), seg_b.to_rust_tuple()])
        >>> bax.format(xlabel=r"Wavelength ($\lambda$, nm)", ylabel="Flux ($F$)")
        >>> bax.save("axis_segment_tuple.svg")
        """
        return (
            (self.lo, self.hi, self.weight)
            if self.weight is not None
            else (self.lo, self.hi)
        )


SegmentInput: TypeAlias = (
    AxisSegment
    | tuple[Any, Any]
    | tuple[Any, Any, float | None]
    | Sequence[Any]
    | Mapping[str, Any]
)


class _BrokenArtistList(_ArtistList):
    """``_ArtistList`` whose ``.format(...)`` chains to the parent :class:`BrokenAxes`."""

    def __init__(self, bax: BrokenAxes, items: Sequence[_ArtistHandle] = ()) -> None:
        super().__init__(bax.axs[0], items)
        self._bax = bax

    def format(self, **kwargs: Any) -> BrokenAxes:  # type: ignore[override]
        return self._bax.format(**kwargs)


def _pop_alias(kw: dict[str, Any], *keys: str, default: Any = None) -> Any:
    """Pop all alias keys from ``kw`` and return the first non-``None`` value."""
    vals = [kw.pop(k, None) for k in keys]
    return first_not_none(*vals, default=default)


def _coerce_segment_endpoint(val: Any, *, name: str) -> tuple[float, bool]:
    if isinstance(val, bool):
        raise TypeError(f"{name} endpoint must be numeric or datetime, not bool")
    is_dt = is_datetime_scalar(val)
    fval = coerce_coord_scalar(val) if is_dt else float(val)
    if not math.isfinite(fval):
        raise ValueError(f"{name} endpoint must be finite, got {val!r}")
    return fval, is_dt


def _parse_segments(
    raw: Sequence[SegmentInput] | np.ndarray | None, *, name: str
) -> tuple[list[AxisSegment] | None, bool]:
    if raw is None:
        return None, False
    if isinstance(raw, (str, bytes, Mapping, AxisSegment)):
        raise TypeError(
            f"{name} must be a sequence of (lo, hi) segments, e.g. ((0, 10), (90, 100))"
        )
    if isinstance(raw, np.ndarray):
        if raw.ndim != 2 or raw.shape[1] not in (2, 3):
            raise ValueError(
                f"{name} array must have shape (N, 2) or (N, 3), got {raw.shape}"
            )
        items = raw.tolist()
    else:
        items = list(raw)

    if not items:
        raise ValueError(f"{name} must contain at least one segment")
    if len(items) in (2, 3) and all(
        isinstance(v, (int, float, np.number)) or is_datetime_scalar(v) for v in items
    ):
        raise ValueError(
            f"{name} must be a sequence of segment pairs (e.g. ((0, 10), (90, 100))), "
            f"got flat sequence {raw!r}"
        )

    parsed: list[AxisSegment] = []
    has_dt = False
    for idx, item in enumerate(items):
        if isinstance(item, AxisSegment):
            parsed.append(item)
            continue
        if isinstance(item, Mapping):
            if "lo" not in item or "hi" not in item:
                raise ValueError(
                    f"{name}[{idx}] mapping must contain 'lo' and 'hi' keys"
                )
            lo_r, hi_r, weight = item["lo"], item["hi"], item.get("weight")
        elif isinstance(item, (Sequence, np.ndarray)) and not isinstance(
            item, (str, bytes)
        ):
            seq = list(item)
            if len(seq) not in (2, 3):
                raise ValueError(
                    f"Invalid segment at {name}[{idx}]: expected (lo, hi), (lo, hi, weight), or dict"
                )
            lo_r, hi_r, weight = seq[0], seq[1], (seq[2] if len(seq) == 3 else None)
        else:
            raise ValueError(
                f"Invalid segment at {name}[{idx}]: expected (lo, hi), (lo, hi, weight), or dict"
            )
        lo, dt_lo = _coerce_segment_endpoint(lo_r, name=f"{name}[{idx}][0]")
        hi, dt_hi = _coerce_segment_endpoint(hi_r, name=f"{name}[{idx}][1]")
        has_dt = has_dt or dt_lo or dt_hi
        parsed.append(AxisSegment(lo=lo, hi=hi, weight=weight))
    return parsed, has_dt


def _normalize_y_segments_top_to_bottom(
    segments: list[AxisSegment] | None,
) -> list[AxisSegment] | None:
    if segments and len(segments) >= 2 and all(not s.is_descending for s in segments):
        mids = [s.midpoint for s in segments]
        if mids[0] < mids[-1] and all(
            mids[i] <= mids[i + 1] for i in range(len(mids) - 1)
        ):
            return list(reversed(segments))
    return segments


def _resolve_figure_cycle_colors(fig: Figure) -> list[str]:
    try:
        spec_doc = json.loads(fig._handle.spec_meta_json())
    except (TypeError, ValueError, RuntimeError):
        return list(_DEFAULT_CYCLE_HEX)
    axes_list = spec_doc.get("axes") or []
    raw_colors = (
        ((axes_list[0].get("config") or {}).get("cycle") or {}).get("colors")
        if axes_list
        else None
    ) or ((spec_doc.get("theme") or {}).get("cycle") or {}).get("colors")
    out: list[str] = []
    for c in raw_colors or ():
        if isinstance(c, str):
            out.append(c)
        elif isinstance(c, Mapping):
            rgba = tuple(float(c.get(k, d)) for k, d in zip("rgba", (0, 0, 0, 1)))
            out.append(rgba_to_hex(rgba, include_alpha=(rgba[3] < 0.999)))
    return out or list(_DEFAULT_CYCLE_HEX)


def _normalize_step_mode(mode: str) -> str | None:
    norm = mode.strip().lower()
    if norm in ("steps-pre", "pre"):
        return "pre"
    if norm in ("steps-post", "post", "steps"):
        return "post"
    if norm in ("steps-mid", "mid"):
        return "mid"
    if norm in ("", "none", "default"):
        return None
    raise ValueError(f"step must be 'pre', 'post', 'mid', or None; got {mode!r}")


def _expand_step_runs(
    x: np.ndarray, *ys: np.ndarray, valid: np.ndarray, mode: str, min_run: int = 1
) -> tuple[np.ndarray, ...]:
    norm = _normalize_step_mode(mode)
    chunks: list[list[np.ndarray]] = [[] for _ in range(1 + len(ys))]
    nan_sep = np.array([np.nan], dtype=np.float64)
    for s_i, e_i in finite_runs(valid):
        if e_i - s_i < min_run:
            continue
        if chunks[0]:
            for buf in chunks:
                buf.append(nan_sep)
        xr, yrs = x[s_i:e_i], [y[s_i:e_i] for y in ys]
        n = xr.size
        if norm is None or n < 2:
            expanded: tuple[np.ndarray, ...] = (xr, *yrs)
        elif norm in ("pre", "post"):
            xn = np.empty(2 * n - 1, dtype=np.float64)
            xn[0::2], xn[1::2] = xr, (xr[:-1] if norm == "pre" else xr[1:])
            out_ys = []
            for yr in yrs:
                yn = np.empty(2 * n - 1, dtype=np.float64)
                if norm == "pre":
                    yn[0], yn[1::2], yn[2::2] = yr[0], yr[1:], yr[1:]
                else:
                    yn[:-1:2], yn[1::2], yn[-1] = yr[:-1], yr[:-1], yr[-1]
                out_ys.append(yn)
            expanded = (xn, *out_ys)
        else:
            xm = 0.5 * (xr[:-1] + xr[1:])
            xn = np.empty(2 * n, dtype=np.float64)
            xn[0], xn[1:-1:2], xn[2:-1:2], xn[-1] = xr[0], xm, xm, xr[-1]
            expanded = (xn, *(np.repeat(yr, 2) for yr in yrs))
        for buf, arr in zip(chunks, expanded):
            buf.append(arr)
    if not chunks[0]:
        return tuple(np.empty(0, dtype=np.float64) for _ in chunks)
    return tuple(np.concatenate(buf) for buf in chunks)


def _hue_group_masks(hue_arr: np.ndarray) -> list[tuple[Any, np.ndarray]]:
    n = int(hue_arr.size)
    nan_key = object()
    buckets: dict[Any, tuple[Any, list[int]]] = {}
    for idx, val in enumerate(hue_arr.tolist()):
        key = (
            nan_key
            if isinstance(val, (float, np.floating)) and math.isnan(float(val))
            else val
        )
        buckets.setdefault(key, (val, []))[1].append(idx)
    out: list[tuple[Any, np.ndarray]] = []
    for level, indices in buckets.values():
        mask = np.zeros(n, dtype=bool)
        mask[indices] = True
        out.append((level, mask))
    return out


def _resolve_slash_size(d: float | None, diag_size: float | None) -> float:
    raw = diag_size if diag_size is not None else d
    if raw is None:
        return 0.0
    if isinstance(raw, bool):
        raise TypeError("d/diag_size must be a float or None, not bool")
    val = float(raw)
    if not math.isfinite(val) or val < 0.0:
        raise ValueError(f"d/diag_size must be finite and >= 0, got {raw!r}")
    return val


def _resolve_slash_font_size(diagonal_slash_size: float) -> float | None:
    if not math.isfinite(diagonal_slash_size) or diagonal_slash_size <= 0.0:
        return None
    if diagonal_slash_size <= 1.0:
        return max(5.0, min(24.0, diagonal_slash_size * 450.0))
    return max(4.0, min(36.0, diagonal_slash_size))


def _parse_gap_fraction(val: float | str | None, *, name: str, n_segs: int) -> float:
    if val is None:
        return 0.0 if n_segs <= 1 else 0.05
    if isinstance(val, bool):
        raise TypeError(
            f"{name} must be a non-negative float or percentage string, not bool"
        )
    if isinstance(val, (int, float, np.number)):
        gap = float(val)
    elif isinstance(val, str):
        s = val.strip().lower()
        try:
            gap = float(s)
        except ValueError:
            if s.endswith("%"):
                try:
                    gap = float(s[:-1].strip()) * 0.01
                except ValueError as exc:
                    raise ValueError(
                        f"Could not parse {name}={val!r} as a percentage gap fraction"
                    ) from exc
            elif any(s.endswith(unit) for unit in _PHYSICAL_GAP_UNITS):
                raise ValueError(
                    f"Embedded ax.broken_axis() does not support physical spacing unit "
                    f"{val!r} for {name!r}; inset slots use dimensionless fractions in "
                    f"[0, 1) (e.g. 0.06) or percentage strings (e.g. '6%')."
                )
            else:
                raise ValueError(
                    f"Could not parse {name}={val!r} as a gap fraction; pass a finite "
                    f"float in [0, 1) or a percentage string like '6%'."
                )
    else:
        raise TypeError(
            f"{name} must be a non-negative float or percentage string, got {type(val).__name__}"
        )
    if not math.isfinite(gap) or gap < 0.0 or gap >= 1.0:
        raise ValueError(f"{name} must be finite and in [0, 1), got {val!r}")
    return 0.0 if n_segs <= 1 else gap


def _normalize_ratios(
    raw: Sequence[float] | np.ndarray, n: int, *, name: str
) -> list[float]:
    if isinstance(raw, (str, bytes)):
        raise TypeError(f"{name} must be a sequence of {n} positive numbers")
    vals = list(raw)
    if len(vals) != n:
        raise ValueError(f"{name} length ({len(vals)}) must match segment count ({n})")
    out: list[float] = []
    for item in vals:
        if isinstance(item, bool):
            raise TypeError(f"{name} entries must be positive floats, not bool")
        fv = float(item)
        if not math.isfinite(fv) or fv <= 0.0:
            raise ValueError(f"{name} entries must be finite and > 0, got {item!r}")
        out.append(fv)
    total = sum(out)
    return [v / total for v in out]


def _compute_inset_rects(
    x_ratios: Sequence[float],
    y_ratios: Sequence[float],
    *,
    gap_x: float,
    gap_y: float,
) -> tuple[list[list[list[float]]], list[float], list[float]]:
    """Compute local [x0, y0, w, h] inset rectangles in host [0..1, 0..1] coords."""
    ncols = len(x_ratios)
    nrows = len(y_ratios)
    eff_gx = min(gap_x, 0.6 / (ncols - 1)) if ncols > 1 else 0.0
    eff_gy = min(gap_y, 0.6 / (nrows - 1)) if nrows > 1 else 0.0
    avail_w = 1.0 - eff_gx * max(0, ncols - 1)
    avail_h = 1.0 - eff_gy * max(0, nrows - 1)

    x_sum = sum(x_ratios)
    y_sum = sum(y_ratios)
    col_widths = [avail_w * (float(r) / x_sum) for r in x_ratios]
    row_heights = [avail_h * (float(r) / y_sum) for r in y_ratios]

    col_x0s: list[float] = []
    cur_x = 0.0
    for w in col_widths:
        col_x0s.append(cur_x)
        cur_x += w + eff_gx

    row_y0s: list[float] = []
    cur_top = 1.0
    for h in row_heights:
        y0 = max(0.0, cur_top - h)
        row_y0s.append(y0)
        cur_top = y0 - eff_gy

    rects = [
        [[col_x0s[c], row_y0s[r], col_widths[c], row_heights[r]] for c in range(ncols)]
        for r in range(nrows)
    ]
    return rects, col_widths, row_heights


from .._spec_tree import find_axes_spec as _find_ax_spec_by_id


def _apply_despine_to_grid(axs: AxesGrid, despine: bool | None) -> None:
    if despine is True:
        for ax in axs.flat:
            ax.format(spines={"top": False, "right": False})
    elif despine is False:
        for ax in axs.flat:
            ax.format(spines=True)


def _apply_custom_tilt_slashes(
    handle: Any,
    axs: AxesGrid,
    x_tuples: list[tuple[float, float] | tuple[float, float, float]] | None,
    y_tuples: list[tuple[float, float] | tuple[float, float, float]] | None,
    *,
    slash_d: float,
    tilt: float,
) -> None:
    fs = _resolve_slash_font_size(slash_d)
    if fs is None:
        return
    spec_doc = json.loads(handle.spec_meta_json())
    theme_doc = spec_doc.get("theme") or {}
    default_spines = theme_doc.get("axes_spines") or {
        "left": True,
        "right": True,
        "top": True,
        "bottom": True,
    }
    raw_ec = theme_doc.get("axes_edgecolor")
    if isinstance(raw_ec, Mapping):
        rgba = tuple(float(raw_ec.get(k, d)) for k, d in zip("rgba", (0, 0, 0, 1)))
        ec_hex = rgba_to_hex(rgba, include_alpha=(rgba[3] < 0.999))
    elif isinstance(raw_ec, str):
        ec_hex = raw_ec
    else:
        ec_hex = "#000000"

    nrows, ncols = axs.shape
    rot_x = 45.0 - float(tilt)
    rot_y = 75.0 - float(tilt)

    for r in range(nrows):
        for c in range(ncols):
            ax = axs[r, c]
            ax_doc = _find_ax_spec_by_id(spec_doc, ax._id) or {}
            spines = (ax_doc.get("config") or {}).get("spines") or default_spines
            if x_tuples is not None and ncols > 1:
                for has_gap, along in ((c + 1 < ncols, 1.0), (c > 0, 0.0)):
                    if not has_gap:
                        continue
                    for visible, across in (
                        (bool(spines.get("bottom", True)), 0.0),
                        (bool(spines.get("top", True)), 1.0),
                    ):
                        if visible:
                            handle.add_annotation(
                                ax._id,
                                "/",
                                along,
                                across,
                                color=ec_hex,
                                font_size=fs,
                                align="center",
                                valign="center",
                                in_axes_fraction=True,
                                rotation_deg=rot_x,
                            )
            if y_tuples is not None and nrows > 1:
                for has_gap, along in ((r + 1 < nrows, 0.0), (r > 0, 1.0)):
                    if not has_gap:
                        continue
                    for visible, across in (
                        (bool(spines.get("left", True)), 0.0),
                        (bool(spines.get("right", True)), 1.0),
                    ):
                        if visible:
                            handle.add_annotation(
                                ax._id,
                                "/",
                                across,
                                along,
                                color=ec_hex,
                                font_size=fs,
                                align="center",
                                valign="center",
                                in_axes_fraction=True,
                                rotation_deg=rot_y,
                            )


def _configure_grid_broken_axes(
    handle: Any,
    axs: AxesGrid,
    x_tuples: list[tuple[float, float] | tuple[float, float, float]] | None,
    y_tuples: list[tuple[float, float] | tuple[float, float, float]] | None,
    *,
    diagonal_slash_size: float,
    apply_ratios: bool,
) -> None:
    nrows, ncols = axs.shape

    def _cfg(axis: str, slash: float, ratios: bool) -> None:
        tuples = x_tuples if axis == "x" else y_tuples
        assert tuples is not None
        for i in range(nrows if axis == "x" else ncols):
            ids = (
                [axs[i, c]._id for c in range(ncols)]
                if axis == "x"
                else [axs[r, i]._id for r in range(nrows)]
            )
            handle.configure_broken_axes(
                ids,
                tuples,
                axis=axis,
                diagonal_slash_size=slash,
                apply_ratios=(i == 0 and ratios),
            )

    if x_tuples is not None and y_tuples is not None:
        _cfg("x", 0.0, apply_ratios)
        _cfg("y", diagonal_slash_size, apply_ratios)
        _cfg("x", diagonal_slash_size, False)
    elif x_tuples is not None:
        _cfg("x", diagonal_slash_size, apply_ratios)
    elif y_tuples is not None:
        _cfg("y", diagonal_slash_size, apply_ratios)


def _snapshot_axes_annotations(
    handle: Any, axs: AxesGrid
) -> dict[int, list[dict[str, Any]]]:
    spec_doc = json.loads(handle.spec_meta_json())
    out: dict[int, list[dict[str, Any]]] = {}
    for ax in axs.flat:
        ax_doc = _find_ax_spec_by_id(spec_doc, ax._id)
        anns = ax_doc.get("annotations") if isinstance(ax_doc, dict) else None
        out[ax._id] = list(anns) if isinstance(anns, list) else []
    return out


def _configure_broken_grid_with_options(
    handle: Any,
    axs: AxesGrid,
    x_tuples: list[tuple[float, float] | tuple[float, float, float]] | None,
    y_tuples: list[tuple[float, float] | tuple[float, float, float]] | None,
    *,
    slash_d: float,
    tilt: float | None,
    despine: bool | None,
    apply_ratios: bool,
) -> dict[int, list[dict[str, Any]]]:
    _apply_despine_to_grid(axs, despine)
    pre_counts: dict[int, int] | None = None
    if slash_d > 0.0:
        pre_anns = _snapshot_axes_annotations(handle, axs)
        pre_counts = {aid: len(anns) for aid, anns in pre_anns.items()}
    if tilt is not None:
        _configure_grid_broken_axes(
            handle,
            axs,
            x_tuples,
            y_tuples,
            diagonal_slash_size=0.0,
            apply_ratios=apply_ratios,
        )
        _apply_custom_tilt_slashes(
            handle, axs, x_tuples, y_tuples, slash_d=slash_d, tilt=tilt
        )
    else:
        _configure_grid_broken_axes(
            handle,
            axs,
            x_tuples,
            y_tuples,
            diagonal_slash_size=slash_d,
            apply_ratios=apply_ratios,
        )
    if pre_counts is None:
        return {ax._id: [] for ax in axs.flat}
    post_anns = _snapshot_axes_annotations(handle, axs)
    return {
        ax._id: list(post_anns.get(ax._id, ())[pre_counts.get(ax._id, 0) :])
        for ax in axs.flat
    }


def _is_tabular_data_obj(obj: Any) -> bool:
    return obj is not None and (
        hasattr(obj, "data_vars")
        or (
            hasattr(obj, "columns")
            and (hasattr(obj, "iloc") or hasattr(obj, "get_column"))
        )
    )


def _resolve_2d_labels(raw_y: Any, eff_label: Any, n_cols: int) -> list[str | None]:
    if isinstance(eff_label, (list, tuple)):
        return [str(v) if v is not None else None for v in eff_label]
    if eff_label is None and hasattr(raw_y, "columns"):
        return [str(cn) for cn in raw_y.columns]
    return [
        str(eff_label) if (eff_label is not None and i == 0) else None
        for i in range(n_cols)
    ]


def _resolve_scatter_sizes(
    eff_s: Any,
    *,
    area_size: bool | None,
    absolute_size: bool | None,
    smin: float | None,
    smax: float | None,
    default_ms: float,
) -> tuple[Any, bool]:
    if eff_s is None:
        return default_ms**2, True
    s_arr = _to_float_array(eff_s)
    eff_area = True if area_size is None else bool(area_size)
    finite_s = s_arr[np.isfinite(s_arr)]
    s_min_d = float(np.min(finite_s)) if finite_s.size else 0.0
    s_max_d = float(np.max(finite_s)) if finite_s.size else 0.0
    if absolute_size is not None:
        rescale = (not bool(absolute_size)) or (smin is not None) or (smax is not None)
    elif smin is not None or smax is not None:
        rescale = True
    elif not eff_area:
        rescale = False
    else:
        rescale = s_arr.size > 1 and s_max_d <= 1.0 + 1e-12 and s_min_d >= 0.0
    if rescale and finite_s.size and s_max_d > s_min_d:
        lo_s = 1.0 if smin is None else float(smin)
        hi_s = (
            (default_ms**2 if eff_area else default_ms) if smax is None else float(smax)
        )
        s_arr = lo_s + (s_arr - s_min_d) / (s_max_d - s_min_d) * (hi_s - lo_s)
    if not eff_area:
        s_arr = np.square(s_arr)
    return s_arr, np.ndim(s_arr) == 0


def _map_frac_span_to_segments(
    f_lo: float, f_hi: float, ratios: Sequence[float]
) -> list[tuple[int, float, float]]:
    lo, hi = max(0.0, min(1.0, float(f_lo))), max(0.0, min(1.0, float(f_hi)))
    if hi < lo:
        lo, hi = hi, lo
    total = float(sum(ratios))
    if total <= 0.0:
        return []
    out: list[tuple[int, float, float]] = []
    acc = 0.0
    for idx, r in enumerate(ratios):
        span = float(r) / total
        seg_start, seg_end = acc, acc + span
        acc = seg_end
        if span <= 0.0:
            continue
        ov_lo, ov_hi = max(lo, seg_start), min(hi, seg_end)
        if ov_hi > ov_lo or (
            ov_hi == ov_lo and hi == lo and seg_start <= lo <= seg_end
        ):
            out.append(
                (
                    idx,
                    max(0.0, min(1.0, (ov_lo - seg_start) / span)),
                    max(0.0, min(1.0, (ov_hi - seg_start) / span)),
                )
            )
    return out


class BrokenAxes:
    """Wrapper around a grid of Plotato ``Axes`` representing broken X and/or Y axes.

    Parameters
    ----------
    fig : Figure
        Parent Plotato ``Figure`` hosting the broken-axis sub-axes grid.
    axs : AxesGrid
        2D ``AxesGrid`` of child sub-axes corresponding to each contiguous
        ``(xlim, ylim)`` data interval cell.
    xlims : sequence of AxisSegment or None, optional
        Ordered horizontal ``AxisSegment`` intervals along the broken X axis,
        or ``None`` when only the Y axis is broken.
    ylims : sequence of AxisSegment or None, optional
        Ordered vertical ``AxisSegment`` intervals along the broken Y axis,
        or ``None`` when only the X axis is broken.
    diagonal_slash_size : float, default 0.015
        Size of diagonal break-slash marks expressed as a fraction of child
        axes dimensions (``0.0`` suppresses break marks).
    tilt : float or None, optional
        Optional inclination angle in degrees for the diagonal break-slash
        marks.
    owned_slashes : Mapping[int, Sequence[dict]] or None, optional
        Mapping from child axes IDs to their owned break-slash annotation specs.
    host_ax : Axes or None, optional
        Original host ``Axes`` slot subdivided when created via
        ``ax.broken_axis(...)``, or ``None`` for figure-level broken axes.
    x_ratios : sequence of float or None, optional
        Relative horizontal span weights across child columns.
    y_ratios : sequence of float or None, optional
        Relative vertical span weights across child rows.
    col_widths : sequence of float or None, optional
        Effective column width weights applied to the layout grid.
    row_heights : sequence of float or None, optional
        Effective row height weights applied to the layout grid.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> from plotato.sci_proj import broken_axes
    >>> x = np.concatenate([np.linspace(0.0, 4.0, 25), np.linspace(96.0, 100.0, 25)])
    >>> y = np.sin(x) + 0.015 * x
    >>> bax = broken_axes(xlims=[(0.0, 4.5), (95.5, 100.0)], xlabel="Time ($t$)", ylabel="Signal ($y$)")
    >>> bax.plot(x, y, color="#2563eb")
    >>> assert "<svg" in bax.fig.to_svg()
    """

    def __init__(
        self,
        fig: Figure,
        axs: AxesGrid,
        *,
        xlims: Sequence[AxisSegment] | None = None,
        ylims: Sequence[AxisSegment] | None = None,
        diagonal_slash_size: float = 0.015,
        tilt: float | None = None,
        owned_slashes: Mapping[int, Sequence[dict[str, Any]]] | None = None,
        host_ax: Axes | None = None,
        x_ratios: Sequence[float] | None = None,
        y_ratios: Sequence[float] | None = None,
        col_widths: Sequence[float] | None = None,
        row_heights: Sequence[float] | None = None,
    ) -> None:
        self.fig = fig
        self.axs = axs
        self._host_ax = host_ax
        self.xlims = tuple(xlims) if xlims is not None else None
        self.ylims = tuple(ylims) if ylims is not None else None
        self._diagonal_slash_size = float(diagonal_slash_size)
        self._tilt: float | None = float(tilt) if tilt is not None else None
        self._owned_slashes: dict[int, list[dict[str, Any]]] = (
            {int(aid): list(anns) for aid, anns in owned_slashes.items()}
            if owned_slashes is not None
            else {ax._id: [] for ax in axs.flat}
        )
        self._nrows, self._ncols = axs.shape
        self._x_tuples = [s.to_rust_tuple() for s in self.xlims] if self.xlims else None
        self._y_tuples = [s.to_rust_tuple() for s in self.ylims] if self.ylims else None
        self._x_ratios = (
            [float(r) for r in x_ratios]
            if x_ratios is not None
            else (
                list(compute_segment_ratios_py(self._x_tuples))
                if self._x_tuples
                else [1.0] * self._ncols
            )
        )
        self._y_ratios = (
            [float(r) for r in y_ratios]
            if y_ratios is not None
            else (
                list(compute_segment_ratios_py(self._y_tuples))
                if self._y_tuples
                else [1.0] * self._nrows
            )
        )
        self._col_widths = (
            [float(w) for w in col_widths]
            if col_widths is not None
            else list(self._x_ratios)
        )
        self._row_heights = (
            [float(h) for h in row_heights]
            if row_heights is not None
            else list(self._y_ratios)
        )
        self._cycle_colors = _resolve_figure_cycle_colors(fig)
        self._cycle_idx = 0
        self._last_mappable: Mappable | None = None
        self._user_unbroken_xmin: float | None = None
        self._user_unbroken_xmax: float | None = None
        self._user_unbroken_ymin: float | None = None
        self._user_unbroken_ymax: float | None = None
        self._unbroken_x_bounds: list[float] | None = None
        self._unbroken_y_bounds: list[float] | None = None
        self._unbroken_x_pos_bounds: list[float] | None = None
        self._unbroken_y_pos_bounds: list[float] | None = None
        self._unbroken_xscale: str = "linear"
        self._unbroken_yscale: str = "linear"

    @property
    def host_ax(self) -> Axes | None:
        """Parent host :class:`Axes` when embedded via :func:`broken_axes_in_axes`, else ``None``."""
        return self._host_ax

    @property
    def shape(self) -> tuple[int, int]:
        """Grid dimensions ``(nrows, ncols)`` of the underlying broken-axis sub-axes."""
        return (self._nrows, self._ncols)

    def _record_unbroken_values(
        self,
        x_vals: np.ndarray | Sequence[float] | None = None,
        y_vals: np.ndarray | Sequence[float] | None = None,
    ) -> None:
        if self.xlims is None and x_vals is not None:
            arr = np.asarray(x_vals, dtype=np.float64).ravel()
            fin = arr[np.isfinite(arr)]
            if fin.size:
                lo, hi = float(np.min(fin)), float(np.max(fin))
                if self._unbroken_x_bounds is None:
                    self._unbroken_x_bounds = [lo, hi]
                else:
                    self._unbroken_x_bounds[0] = min(self._unbroken_x_bounds[0], lo)
                    self._unbroken_x_bounds[1] = max(self._unbroken_x_bounds[1], hi)
                pos = fin[fin > 0.0]
                if pos.size:
                    plo, phi = float(np.min(pos)), float(np.max(pos))
                    if self._unbroken_x_pos_bounds is None:
                        self._unbroken_x_pos_bounds = [plo, phi]
                    else:
                        self._unbroken_x_pos_bounds[0] = min(
                            self._unbroken_x_pos_bounds[0], plo
                        )
                        self._unbroken_x_pos_bounds[1] = max(
                            self._unbroken_x_pos_bounds[1], phi
                        )
        if self.ylims is None and y_vals is not None:
            arr = np.asarray(y_vals, dtype=np.float64).ravel()
            fin = arr[np.isfinite(arr)]
            if fin.size:
                lo, hi = float(np.min(fin)), float(np.max(fin))
                if self._unbroken_y_bounds is None:
                    self._unbroken_y_bounds = [lo, hi]
                else:
                    self._unbroken_y_bounds[0] = min(self._unbroken_y_bounds[0], lo)
                    self._unbroken_y_bounds[1] = max(self._unbroken_y_bounds[1], hi)
                pos = fin[fin > 0.0]
                if pos.size:
                    plo, phi = float(np.min(pos)), float(np.max(pos))
                    if self._unbroken_y_pos_bounds is None:
                        self._unbroken_y_pos_bounds = [plo, phi]
                    else:
                        self._unbroken_y_pos_bounds[0] = min(
                            self._unbroken_y_pos_bounds[0], plo
                        )
                        self._unbroken_y_pos_bounds[1] = max(
                            self._unbroken_y_pos_bounds[1], phi
                        )

    def _sync_unbroken_limits(self) -> None:
        specs = (
            (
                "x",
                self.xlims,
                self._user_unbroken_xmin,
                self._user_unbroken_xmax,
                self._unbroken_x_bounds,
                self._unbroken_x_pos_bounds,
                self._unbroken_xscale,
            ),
            (
                "y",
                self.ylims,
                self._user_unbroken_ymin,
                self._user_unbroken_ymax,
                self._unbroken_y_bounds,
                self._unbroken_y_pos_bounds,
                self._unbroken_yscale,
            ),
        )
        for axis, segs, user_min, user_max, bounds, pos_bounds, scale in specs:
            if segs is not None:
                continue
            if user_min is not None and user_max is not None:
                continue
            is_partial = (user_min is not None) ^ (user_max is not None)
            if self._host_ax is None and not is_partial:
                continue
            if scale == "log":
                if pos_bounds is None:
                    continue
                b_lo, b_hi = pos_bounds
                if b_lo == b_hi:
                    auto_lo, auto_hi = b_lo / 2.0, b_hi * 2.0
                else:
                    l0, l1 = math.log10(b_lo), math.log10(b_hi)
                    pad = 0.05 * (l1 - l0)
                    auto_lo, auto_hi = 10.0 ** (l0 - pad), 10.0 ** (l1 + pad)
            else:
                if bounds is None:
                    continue
                b_lo, b_hi = bounds
                if b_lo == b_hi:
                    auto_lo, auto_hi = b_lo - 0.5, b_hi + 0.5
                else:
                    pad = 0.05 * (b_hi - b_lo)
                    auto_lo, auto_hi = b_lo - pad, b_hi + pad
            lo = user_min if user_min is not None else auto_lo
            hi = user_max if user_max is not None else auto_hi
            if lo == hi:
                if user_min is not None:
                    hi = lo + (abs(lo) * 0.5 if lo != 0.0 else 1.0)
                else:
                    lo = hi - (abs(hi) * 0.5 if hi != 0.0 else 1.0)
            lim = (lo, hi)
            lim_key = f"{axis}lim"
            for ax in self.axs.flat:
                ax._handle.format_axes(ax._id, **{lim_key: lim})
                ax._format_meta[lim_key] = lim

    def __len__(self) -> int:
        return len(self.axs)

    def __iter__(self) -> Iterator[Axes]:
        return iter(self.axs)

    def __getitem__(self, key: Any) -> Axes | AxesGrid:
        return self.axs[key]

    def __repr__(self) -> str:
        return f"BrokenAxes(shape={self.shape}, xlims={self.xlims!r}, ylims={self.ylims!r})"

    def _next_cycle_color(self) -> str:
        if not self._cycle_colors:
            self._cycle_colors = _resolve_figure_cycle_colors(self.fig)
        col = self._cycle_colors[self._cycle_idx % len(self._cycle_colors)]
        self._cycle_idx += 1
        return col

    def _resolve_call_cycle(
        self,
        cycle: Any = None,
        cycle_kw: dict[str, Any] | None = None,
        *,
        n_items: int = 1,
    ) -> list[dict[str, Any]] | None:
        if cycle is None and not cycle_kw:
            return None
        entries = self.axs[0, 0]._resolve_call_cycle_entries(
            cycle, cycle_kw, n_items=n_items
        )
        return entries[0] if entries is not None else None

    def _split_xy_grid(
        self, x_arr: np.ndarray, y_arr: np.ndarray
    ) -> list[list[tuple[np.ndarray, np.ndarray]]]:
        empty = np.empty(0, dtype=np.float64)
        grid = [
            [(empty, empty) for _ in range(self._ncols)] for _ in range(self._nrows)
        ]
        if x_arr.size == 0 or y_arr.size == 0:
            return grid
        col_streams = (
            [
                (np.asarray(sx, dtype=np.float64), np.asarray(sy, dtype=np.float64))
                for sx, sy in split_xy_segments(x_arr, y_arr, self._x_tuples)
            ]
            if self._x_tuples is not None
            else [(x_arr, y_arr)]
        )
        if self._y_tuples is not None:
            for c, (cx, cy) in enumerate(col_streams):
                if cx.size:
                    for r, (sy, sx) in enumerate(
                        split_xy_segments(cy, cx, self._y_tuples)
                    ):
                        grid[r][c] = (
                            np.asarray(sx, dtype=np.float64),
                            np.asarray(sy, dtype=np.float64),
                        )
        else:
            for c, pair in enumerate(col_streams):
                grid[0][c] = pair
        return grid

    def _filter_points_mask(
        self, x_arr: np.ndarray, y_arr: np.ndarray, row: int, col: int
    ) -> np.ndarray:
        mask = np.isfinite(x_arr) & np.isfinite(y_arr)
        if self.xlims is not None:
            lo, hi = self.xlims[col].bounds
            mask &= (x_arr >= lo) & (x_arr <= hi)
        if self.ylims is not None:
            lo, hi = self.ylims[row].bounds
            mask &= (y_arr >= lo) & (y_arr <= hi)
        return mask

    def _sync_axis_types(
        self, x_cats: list[str] | None, y_cats: list[str] | None, x_dt: bool, y_dt: bool
    ) -> None:
        if x_cats is not None or y_cats is not None or x_dt or y_dt:
            for ax in self.axs.flat:
                ax._apply_auto_axis_types(x_cats, y_cats, x_dt, y_dt)

    def _coerce_xy_pair(
        self, gx: Any, gy: Any, *, name: str, auto_x: bool = False
    ) -> tuple[np.ndarray, np.ndarray]:
        if gy is None or (not auto_x and gx is None):
            raise ValueError(
                f"{name}() requires {'y data' if auto_x else 'both x and y data'}"
            )
        if isinstance(gy, np.ma.MaskedArray):
            gy = np.ma.filled(gy, np.nan)
        if isinstance(gx, np.ma.MaskedArray):
            gx = np.ma.filled(gx, np.nan)
        if gx is None:
            gx = np.arange(len(gy), dtype=np.float64)
        x_num, x_cats, x_dt = to_numeric_or_categorical(gx)
        y_num, y_cats, y_dt = to_numeric_or_categorical(gy)
        self._sync_axis_types(x_cats, y_cats, x_dt, y_dt)
        x_f, y_f = _to_float_array(x_num).ravel(), _to_float_array(y_num).ravel()
        if x_f.size != y_f.size:
            raise ValueError(
                f"x ({x_f.size}) and y ({y_f.size}) must have the same length"
            )
        return x_f, y_f

    def _spans(self, axis: str, lo: float, hi: float) -> list[tuple[int, float, float]]:
        if axis == "x":
            if float(lo) <= 0.0 and float(hi) >= 1.0:
                return [(c, 0.0, 1.0) for c in range(self._ncols)]
            return _map_frac_span_to_segments(float(lo), float(hi), self._x_ratios)
        if float(lo) <= 0.0 and float(hi) >= 1.0:
            return [(r, 0.0, 1.0) for r in range(self._nrows)]
        bottom_up = _map_frac_span_to_segments(
            float(lo), float(hi), list(reversed(self._y_ratios))
        )
        return [(self._nrows - 1 - rev_r, a, b) for rev_r, a, b in bottom_up]

    # ------------------------------------------------------------------
    # Plotting Methods
    # ------------------------------------------------------------------

    def plot(
        self,
        *args: Any,
        data: Any = None,
        x: Any = None,
        y: Any = None,
        hue: Any = None,
        by: Any = None,
        label: Any = None,
        color: Any = None,
        linewidth: float | None = None,
        linestyle: str | None = None,
        marker: str | None = None,
        markersize: float | None = None,
        alpha: float = 1.0,
        step: str | None = None,
        zorder: int | None = None,
        legend: Any = None,
        legend_kw: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> _BrokenArtistList:
        """Plot 2D lines and/or markers automatically split across broken segments.

        Clips and broadcasts each curve across every matching sub-axes cell,
        maintaining consistent series colors, deduplicated legend handles, and
        synchronized limits along any unbroken axis.

        Parameters
        ----------
        *args : Any
            Matplotlib-style positional series arguments: ``(y,)``, ``(x, y)``,
            ``(x, y, fmt)``, multiple ``(x, y[, fmt])`` groups, or a single
            tabular DataFrame/mapping when ``data`` is omitted.
        data : DataFrame, Mapping, or None, optional
            Optional tabular dataset (pandas/Polars DataFrame, PyArrow Table,
            or column dict) used to resolve column-name strings in ``x``, ``y``,
            ``hue``, or ``by``.
        x : array-like, str, or None, optional
            1D x-axis coordinates (numeric or datetime) or a column name in
            ``data``.
        y : array-like, str, or None, optional
            1D or 2D y-axis series values matching ``x`` or a column name in
            ``data``.
        hue : array-like, str, or None, optional
            Optional categorical grouping variable (array or column name in
            ``data``) splitting the data into color-cycled traces.
        by : array-like, str, or None, optional
            Alias for ``hue`` grouping rows into separate labeled curves.
        label : str, sequence of str, or None, optional
            Legend label (or sequence of labels for multi-column ``y``).
        color : str, tuple, sequence of colors, or None, optional
            Stroke color(s) overriding the broken-axes color cycle.
        linewidth : float or None, optional
            Line stroke width in points.
        linestyle : str or None, optional
            Dash pattern (e.g. ``'-'``, ``'--'``, ``':'``, ``'-.'``).
        marker : str or None, optional
            Marker glyph placed at data vertices (e.g. ``'o'``, ``'s'``).
        markersize : float or None, optional
            Marker size in points.
        alpha : float, default 1.0
            Line and marker opacity in ``[0, 1]``.
        step : {'pre', 'post', 'mid'} or None, optional
            Optional step-function interpolation mode.
        zorder : int or None, optional
            Drawing order for the line series.
        legend : bool, str, or None, optional
            When truthy, add a unified deduplicated legend across the broken
            panels.
        legend_kw : dict or None, optional
            Additional keyword arguments forwarded to :meth:`legend`.
        **kwargs : Any
            Additional styling and Plotato line keyword arguments forwarded to
            each underlying ``ax.plot()`` call (such as ``lw``, ``ls``, ``ms``,
            ``cycle``, ``means``, ``medians``, or ``shadedata``).

        Returns
        -------
        _BrokenArtistList
            Collection of created artist handles whose ``.format(...)`` chains
            back to this :class:`BrokenAxes`.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> from plotato.sci_proj import broken_axes
        >>> t = np.concatenate([np.linspace(0.0, 10.0, 60), np.linspace(90.0, 100.0, 60)])
        >>> signal = np.where(t < 20.0, 1.8 * np.exp(-0.25 * t), 0.15 + 0.6 * np.exp(-0.3 * (t - 90.0)))
        >>> bax = broken_axes(xlims=[(0.0, 10.0), (90.0, 100.0)], refwidth=4.6)
        >>> bax.plot(t, signal, color="#1d4ed8", linewidth=1.8, label="Transient response")
        >>> bax.format(xlabel="Time ($t$, s)", ylabel="Voltage ($V$, mV)", legend="ur")
        >>> bax.save("broken_axes_plot.svg")
        """
        kw = dict(kwargs)
        eff_label = first_not_none(kw.pop("labels", None), label)

        if len(args) > 3 and data is None and x is None and y is None:
            fwd = dict(
                color=color,
                linewidth=linewidth,
                linestyle=linestyle,
                marker=marker,
                markersize=markersize,
                alpha=alpha,
                step=step,
                zorder=zorder,
                **kw,
            )
            seq_lbls = (
                list(eff_label)
                if isinstance(eff_label, Sequence)
                and not isinstance(eff_label, (str, bytes))
                else None
            )
            handles: list[_ArtistHandle] = []
            i = grp = 0
            while i < len(args):
                n_take = (
                    3
                    if (i + 2 < len(args) and isinstance(args[i + 2], str))
                    else min(2, len(args) - i)
                )
                g_lbl = (
                    (seq_lbls[grp] if grp < len(seq_lbls) else None)
                    if seq_lbls is not None
                    else eff_label
                )
                handles.extend(self.plot(*args[i : i + n_take], label=g_lbl, **fwd))
                i += n_take
                grp += 1
            if legend:
                self.legend(**(legend_kw or {}))
            return _BrokenArtistList(self, handles)

        fmt: str | None = None
        if len(args) == 1:
            if (
                data is None
                and any(v is not None for v in (x, y, hue, by))
                and _is_tabular_data_obj(args[0])
            ):
                data = args[0]
            else:
                y = args[0]
        elif len(args) == 2:
            if isinstance(args[1], str) and data is None and x is None and y is None:
                y, fmt = args[0], args[1]
            else:
                x, y = args[0], args[1]
        elif len(args) == 3:
            x, y, fmt = args
        elif len(args) > 3:
            raise TypeError(
                f"plot() expected at most 3 positional arguments, got {len(args)}"
            )

        if data is None and x is None and y is not None and hasattr(y, "index"):
            if hasattr(y, "columns"):
                x = y.index
            elif hasattr(y, "name"):
                x = y.index
                if eff_label is None and getattr(y, "name", None) is not None:
                    eff_label = str(y.name)

        fmt_col, fmt_mk, fmt_ls = _parse_mpl_fmt(fmt) if fmt else (None, None, None)
        r_col = _coerce_single_color(first_not_none(color, kw.pop("c", None), fmt_col))
        r_lw = first_not_none(
            linewidth,
            kw.pop("lw", None),
            float(rc["linewidth"]) if rc.is_explicit("linewidth") else None,
        )
        r_ls = first_not_none(linestyle, kw.pop("ls", None), fmt_ls)
        r_mk = first_not_none(marker, fmt_mk)
        r_ms = first_not_none(markersize, kw.pop("ms", None))
        r_mfc = _coerce_single_color(_pop_alias(kw, "markerfacecolor", "mfc"))
        r_mec = _coerce_single_color(_pop_alias(kw, "markeredgecolor", "mec"))
        raw_mew = _pop_alias(kw, "markeredgewidth", "mew")
        r_mew = float(raw_mew) if raw_mew is not None else None
        r_step = first_not_none(step, kw.pop("drawstyle", None))
        negpos = bool(kw.pop("negpos", False))
        negcolor, poscolor = kw.pop("negcolor", None), kw.pop("poscolor", None)
        cycle, cycle_kw = kw.pop("cycle", None), kw.pop("cycle_kw", None)

        n_cyc_hint = 1
        if data is None and hue is None and by is None and y is not None:
            try:
                if (y_pr := np.asarray(y)).ndim == 2:
                    n_cyc_hint = int(y_pr.shape[1])
            except (TypeError, ValueError):
                pass
        call_entries = self._resolve_call_cycle(cycle, cycle_kw, n_items=n_cyc_hint)
        created: list[_ArtistHandle] = []

        def _emit(
            x_f: np.ndarray, y_f: np.ndarray, lbl_str: str | None, idx: int
        ) -> None:
            ent = call_entries[idx % len(call_entries)] if call_entries else {}
            g_col = (
                r_col
                if r_col is not None
                else ent.get("color", self._next_cycle_color())
            )
            g_ls = first_not_none(r_ls, ent.get("linestyle"))
            g_lw = first_not_none(r_lw, ent.get("linewidth"))
            g_mk = first_not_none(r_mk, ent.get("marker"))
            g_ms = first_not_none(r_ms, ent.get("markersize"))
            g_alpha = float(ent.get("alpha", alpha))

            mk_kw = dict(
                marker=g_mk,
                markersize=g_ms,
                markerfacecolor=r_mfc,
                markeredgecolor=r_mec,
                markeredgewidth=r_mew,
            )
            no_mk = dict(marker=None, markersize=None)
            has_mk = g_mk is not None and str(g_mk).strip().lower() not in ("", "none")
            line_hidden = g_ls is not None and str(g_ls).strip().lower() in ("", "none")

            if r_step and not line_hidden and x_f.size >= 2:
                line_x, line_y = _expand_step_runs(
                    x_f,
                    y_f,
                    valid=np.isfinite(x_f) & np.isfinite(y_f),
                    mode=str(r_step),
                )
            else:
                if r_step and not line_hidden:
                    _normalize_step_mode(str(r_step))
                line_x, line_y = x_f, y_f

            split_grid = self._split_xy_grid(line_x, line_y)
            labeled = emitted = False
            sep_mk = has_mk and not line_hidden
            base_kw = dict(
                color=g_col,
                linewidth=g_lw,
                alpha=g_alpha,
                step=None,
                zorder=zorder,
                negpos=negpos,
                negcolor=negcolor,
                poscolor=poscolor,
            )

            for r in range(self._nrows):
                for c_idx in range(self._ncols):
                    ax = self.axs[r, c_idx]
                    sx, sy = split_grid[r][c_idx]
                    pt_mask = (
                        self._filter_points_mask(x_f, y_f, r, c_idx) if has_mk else None
                    )
                    has_line = sx.size > 0 and bool(
                        np.any(np.isfinite(sx) & np.isfinite(sy))
                    )
                    has_pts = pt_mask is not None and bool(np.any(pt_mask))
                    if not has_line and not has_pts:
                        continue
                    if line_hidden:
                        if has_pts and pt_mask is not None:
                            ax._emit_line_or_negpos(
                                x_f[pt_mask],
                                y_f[pt_mask],
                                label=lbl_str if not labeled else None,
                                linestyle="none",
                                **mk_kw,
                                **base_kw,
                            )
                            self._record_unbroken_values(x_f[pt_mask], y_f[pt_mask])
                            labeled = emitted = True
                    elif sep_mk:
                        if has_line:
                            ax._emit_line_or_negpos(
                                sx, sy, label=None, linestyle=g_ls, **no_mk, **base_kw
                            )
                            self._record_unbroken_values(sx, sy)
                            emitted = True
                        if has_pts and pt_mask is not None:
                            ax._emit_line_or_negpos(
                                x_f[pt_mask],
                                y_f[pt_mask],
                                label=None,
                                linestyle="none",
                                **mk_kw,
                                **base_kw,
                            )
                            self._record_unbroken_values(x_f[pt_mask], y_f[pt_mask])
                            emitted = True
                    elif has_line:
                        ax._emit_line_or_negpos(
                            sx,
                            sy,
                            label=lbl_str if not labeled else None,
                            linestyle=g_ls,
                            **no_mk,
                            **base_kw,
                        )
                        self._record_unbroken_values(sx, sy)
                        labeled = emitted = True

            self._sync_unbroken_limits()
            fin_y = y_f[np.isfinite(y_f)]
            swatch_col = (
                (
                    (negcolor or "#d62728")
                    if (fin_y.size and not np.any(fin_y >= 0.0))
                    else (poscolor or "#1f77b4")
                )
                if negpos
                else g_col
            )
            if lbl_str is not None and (not labeled or not emitted):
                empty = np.empty(0, dtype=np.float64)
                self.axs[0, 0]._handle.add_line(
                    self.axs[0, 0]._id,
                    empty,
                    empty,
                    label=lbl_str,
                    color=swatch_col,
                    linewidth=g_lw,
                    linestyle=g_ls,
                    alpha=g_alpha,
                    step=None,
                    zorder=zorder,
                    **mk_kw,
                )
            created.append(
                _ArtistHandle(
                    self.axs[0, 0],
                    kind="line",
                    label=lbl_str,
                    color=swatch_col,
                    linewidth=g_lw,
                    linestyle=g_ls,
                    drawstyle=r_step,
                    alpha=g_alpha,
                    **mk_kw,
                )
            )

        if data is None and hue is None and by is None and y is not None:
            try:
                y_arr = _to_float_array(y)
            except (TypeError, ValueError):
                y_arr = None
            if y_arr is not None and y_arr.ndim == 2:
                x_2d: np.ndarray | None = None
                if x is None:
                    x_num, x_cats, x_dt = (
                        np.arange(y_arr.shape[0], dtype=np.float64),
                        None,
                        False,
                    )
                elif np.asarray(x).ndim == 2:
                    x_2d = _to_float_array(x)
                    x_num, x_cats, x_dt = x_2d[:, 0], None, False
                else:
                    x_num, x_cats, x_dt = to_numeric_or_categorical(x)
                self._sync_axis_types(x_cats, None, x_dt, False)
                mat = (
                    (y_arr if y_arr.shape[0] == x_2d.shape[0] else y_arr.T)
                    if x_2d is not None
                    else (
                        y_arr
                        if y_arr.shape[0] == x_num.size
                        else (y_arr.T if y_arr.shape[1] == x_num.size else y_arr)
                    )
                )
                n_cols = (
                    min(x_2d.shape[1], mat.shape[1])
                    if x_2d is not None
                    else mat.shape[1]
                )
                lbls = _resolve_2d_labels(y, eff_label, n_cols)
                for ci in range(n_cols):
                    col_x = _to_float_array(
                        x_2d[:, ci] if x_2d is not None else x_num
                    ).ravel()
                    col_y = _to_float_array(mat[:, ci]).ravel()
                    if col_x.size != col_y.size:
                        raise ValueError(
                            f"x ({col_x.size}) and y ({col_y.size}) must have the same length"
                        )
                    _emit(col_x, col_y, lbls[ci] if ci < len(lbls) else None, ci)
                if legend:
                    self.legend(**(legend_kw or {}))
                return _BrokenArtistList(self, created)

        for idx, (hue_label, grp) in enumerate(
            extract_grouped_hue(data=data, x=x, y=y, hue=hue, by=by)
        ):
            x_f, y_f = self._coerce_xy_pair(
                grp["x"], grp["y"], name="plot", auto_x=True
            )
            grp_lbl = (
                str(hue_label)
                if hue_label is not None
                else (str(eff_label) if eff_label is not None else None)
            )
            _emit(x_f, y_f, grp_lbl, idx)

        if legend:
            self.legend(**(legend_kw or {}))
        return _BrokenArtistList(self, created)

    line = plot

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
        cmap: Any = None,
        vmin: float | None = None,
        vmax: float | None = None,
        marker: str | None = None,
        alpha: Any = 1.0,
        label: Any = None,
        zorder: int | None = None,
        colorbar: Any = None,
        colorbar_kw: dict[str, Any] | None = None,
        legend: Any = None,
        legend_kw: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> Mappable | _ArtistHandle:
        """Draw a 2D scatter plot filtered cleanly across broken segments.

        Filters points into each matching broken-axis panel while preserving a
        single shared colormap normalization ``[vmin, vmax]`` and marker-size
        scale across all segments.

        Parameters
        ----------
        *args : Any
            Up to 4 positional arguments ``(x, y[, s[, c]])``, or a single
            tabular DataFrame/mapping when ``data`` is omitted.
        x : array-like, str, or None, optional
            1D x-axis coordinates (or column name in ``data``).
        y : array-like, str, or None, optional
            1D y-axis coordinates matching ``x`` (or column name in ``data``).
        s : float, array-like, str, or None, optional
            Scalar marker area or per-point marker areas in points^2 (or column
            name in ``data``).
        c : str, sequence, array-like, or None, optional
            Single color, per-point color sequence, or 1D scalar numeric array
            (or column name in ``data``) mapped through ``cmap`` across all
            broken segments.
        data : DataFrame, Mapping, or None, optional
            Optional tabular container (pandas/Polars DataFrame, PyArrow Table,
            or column dict) used to resolve string column names.
        hue : array-like, str, or None, optional
            Optional categorical grouping variable coloring distinct groups.
        by : array-like, str, or None, optional
            Alias for ``hue`` accepting a 1D categorical array or a column name
            in ``data`` to split scatter points into color-cycled groups.
        color : str, tuple, or None, optional
            Explicit marker face color overriding ``c`` when ``c`` is omitted.
        cmap : str, Colormap, or None, optional
            Colormap name or :class:`Colormap` for scalar ``c`` values.
        vmin : float or None, optional
            Shared lower normalization bound for ``c`` across all panels.
        vmax : float or None, optional
            Shared upper normalization bound for ``c`` across all panels.
        marker : str or None, optional
            Marker glyph (e.g. ``'o'``, ``'^'``, ``'s'``, ``'D'``).
        alpha : float or array-like, default 1.0
            Marker opacity (scalar or per-point array in ``[0, 1]``).
        label : str or None, optional
            Deduplicated legend label string (or sequence of labels for grouped
            series) identifying the scatter dataset across all broken panels.
        zorder : int or None, optional
            Drawing order for the scatter markers.
        colorbar : bool, str, or None, optional
            When truthy (or a location string like ``'r'``), attach a shared
            colorbar via :meth:`colorbar`.
        colorbar_kw : dict or None, optional
            Additional keyword arguments forwarded to :meth:`colorbar`.
        legend : bool, str, or None, optional
            When truthy, attach a unified legend via :meth:`legend`.
        legend_kw : dict or None, optional
            Additional keyword arguments forwarded to :meth:`legend`.
        **kwargs : Any
            Additional keyword arguments forwarded to each underlying
            ``ax.scatter()`` call (e.g. ``edgecolor``, ``edgewidth``,
            ``norm``).

        Returns
        -------
        Mappable or _ArtistHandle
            Returns a shared :class:`Mappable` when numeric colormapping is
            active, otherwise an artist handle for legend integration.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> from plotato.sci_proj import broken_axes
        >>> rng = np.random.default_rng(4)
        >>> x = np.concatenate([rng.uniform(0.5, 4.5, 35), rng.uniform(45.0, 50.0, 20)])
        >>> y = np.concatenate([rng.normal(2.2, 0.35, 35), rng.normal(28.0, 1.4, 20)])
        >>> bax = broken_axes(ylims=[(0.0, 5.0), (22.0, 34.0)], refwidth=4.2)
        >>> m = bax.scatter(x, y, c=y, cmap="plasma", s=40, colorbar="r")
        >>> bax.format(xlabel="Dose ($D$, mg)", ylabel="Response ($R$, a.u.)")
        >>> bax.save("broken_axes_scatter.svg")
        """
        kw = dict(kwargs)
        if len(args) == 1 and data is None and _is_tabular_data_obj(args[0]):
            data = args[0]
        elif args:
            if len(args) > 4:
                raise TypeError(
                    f"scatter() takes at most 4 positional arguments (x, y, s, c), got {len(args)}"
                )
            pos = {"x": x, "y": y, "s": s, "c": c}
            for key, val in zip(("x", "y", "s", "c"), args):
                if pos[key] is not None:
                    raise TypeError(
                        f"scatter() got multiple values for argument {key!r}"
                    )
                pos[key] = val
            x, y, s, c = pos["x"], pos["y"], pos["s"], pos["c"]

        if y is None and x is not None and data is None:
            y = x
            y_probe = np.asarray(y)
            x = np.arange(
                y_probe.shape[0] if y_probe.ndim >= 1 else 1, dtype=np.float64
            )

        raw_cmap = first_not_none(cmap, kw.pop("colormap", None))
        cmap_opts = {k: kw.pop(k, None) for k in _CMAP_OPT_KEYS}
        eff_ec_c = _coerce_single_color(_pop_alias(kw, "edgecolor", "edgecolors", "ec"))
        resolved_ec = (
            None
            if (eff_ec_c is None or str(eff_ec_c).strip().lower() == "none")
            else str(eff_ec_c)
        )
        resolved_ew = _pop_alias(kw, "edgewidth", "linewidths", "linewidth", "lw")
        eff_label = first_not_none(kw.pop("labels", None), label)
        call_entries = self._resolve_call_cycle(
            kw.pop("cycle", None), kw.pop("cycle_kw", None)
        )

        eff_s = first_not_none(s, _pop_alias(kw, "size", "sizes", "ms", "markersize"))
        if data is not None and isinstance(eff_s, str):
            eff_s = extract_1d_values(data=data, key_or_values=eff_s)

        default_ms = (
            float(rc["lines.markersize"]) if rc.is_explicit("lines.markersize") else 6.0
        )
        global_s, _ = _resolve_scatter_sizes(
            eff_s,
            area_size=kw.pop("area_size", None),
            absolute_size=kw.pop("absolute_size", None),
            smin=kw.pop("smin", None),
            smax=kw.pop("smax", None),
            default_ms=default_ms,
        )
        if isinstance(alpha, (list, tuple, np.ndarray)):
            a_arr = np.asarray(alpha, dtype=np.float64).ravel()
            eff_alpha = float(np.nanmean(a_arr)) if a_arr.size else 1.0
        else:
            eff_alpha = float(alpha)

        c_values: np.ndarray | None = None
        per_point_str_colors: list[str] | None = None
        resolved_color: Any = _coerce_single_color(
            first_not_none(color, _pop_alias(kw, "fc", "facecolor", "facecolors"))
        )
        if (
            isinstance(resolved_color, (list, tuple))
            and resolved_color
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

        ref_ax = self.axs[0, 0]
        global_mappable: Mappable | None = None
        if c_values is not None and c_values.ndim == 1:
            style_args = {
                "cmap": raw_cmap,
                "vmin": vmin,
                "vmax": vmax,
                "values_centers": cmap_opts["values"],
                "default_discrete": False,
                **{
                    k: v
                    for k, v in cmap_opts.items()
                    if k != "values"
                    and (
                        v is not None
                        or k in ("symmetric", "positive", "negative", "nozero")
                    )
                },
            }
            for bk in ("symmetric", "positive", "negative", "nozero"):
                style_args[bk] = bool(style_args.get(bk) or False)
            global_mappable = ref_ax._resolve_2d_style(c_values, **style_args)
            global_mappable._array = np.asarray(c_values, dtype=np.float64)
            global_mappable._sizes = global_s
            global_mappable._edgecolors = (
                np.empty((0, 4), dtype=np.float64) if resolved_ec is None else None
            )

        groups = extract_grouped_hue(data=data, x=x, y=y, hue=hue, by=by)
        hue_masks: list[np.ndarray] | None = None
        if (hue is not None or by is not None) and (
            c_values is not None
            or (global_s is not None and not np.isscalar(global_s))
            or per_point_str_colors is not None
        ):
            hue_arr = extract_1d_values(
                data=data, key_or_values=first_not_none(hue, by)
            )
            cand = [m for _, m in _hue_group_masks(hue_arr)]
            if len(cand) == len(groups):
                hue_masks = cand

        s_full = (
            _to_float_array(global_s).ravel()
            if (global_s is not None and not np.isscalar(global_s))
            else None
        )
        c_slices = (
            [c_values[m] for m in hue_masks]
            if (c_values is not None and hue_masks is not None)
            else [c_values] * len(groups)
        )
        s_slices = (
            [s_full[m] for m in hue_masks]
            if (
                s_full is not None
                and hue_masks is not None
                and s_full.size == hue_masks[0].size
            )
            else [global_s] * len(groups)
        )
        str_c_slices: list[list[str] | None] = (
            [
                [v for v, keep in zip(per_point_str_colors, m.tolist()) if keep]
                for m in hue_masks
            ]
            if (
                per_point_str_colors is not None
                and hue_masks is not None
                and len(per_point_str_colors) == hue_masks[0].size
            )
            else [per_point_str_colors] * len(groups)
        )

        last_color = resolved_color
        for idx, ((hue_label, grp), grp_c, grp_s, grp_str_c) in enumerate(
            zip(groups, c_slices, s_slices, str_c_slices)
        ):
            x_arr, y_arr = self._coerce_xy_pair(grp["x"], grp["y"], name="scatter")
            ent = call_entries[idx % len(call_entries)] if call_entries else {}
            grp_label = (
                str(hue_label)
                if hue_label is not None
                else (str(eff_label) if eff_label is not None else None)
            )
            grp_color = (
                resolved_color
                if resolved_color is not None
                else ent.get(
                    "color",
                    self._next_cycle_color()
                    if (grp_c is None and grp_str_c is None)
                    else None,
                )
            )
            grp_mk = first_not_none(marker, ent.get("marker"))
            cyc_ec = first_not_none(
                ent.get("edgecolors"), ent.get("edgecolor"), ent.get("ec")
            )
            grp_ec = first_not_none(
                resolved_ec,
                str(_coerce_single_color(cyc_ec)) if cyc_ec is not None else None,
            )
            grp_ew = first_not_none(
                resolved_ew, ent.get("linewidths"), ent.get("linewidth"), ent.get("lw")
            )
            if grp_ec is not None and grp_ew is None:
                grp_ew = 0.8
            grp_alpha = float(ent.get("alpha", eff_alpha))
            last_color = grp_color

            s_vec = (
                _to_float_array(grp_s).ravel()
                if (
                    grp_s is not None
                    and not np.isscalar(grp_s)
                    and np.asarray(grp_s).size == x_arr.size
                )
                else None
            )
            c_np = np.asarray(grp_c) if grp_c is not None else None
            c_is_1d = c_np is not None and c_np.ndim == 1 and c_np.size == x_arr.size
            c_is_rgba = (
                c_np is not None
                and c_np.ndim == 2
                and c_np.shape[0] == x_arr.size
                and c_np.shape[1] in (3, 4)
            )
            str_c_vec = (
                grp_str_c
                if (grp_str_c is not None and len(grp_str_c) == x_arr.size)
                else None
            )

            labeled = emitted = False
            for r in range(self._nrows):
                for c_idx in range(self._ncols):
                    mask = self._filter_points_mask(x_arr, y_arr, r, c_idx)
                    if not np.any(mask):
                        continue
                    ax = self.axs[r, c_idx]
                    sub_c: Any = (
                        c_np[mask]
                        if (c_np is not None and (c_is_rgba or c_is_1d))
                        else (
                            [v for v, k in zip(str_c_vec, mask.tolist()) if k]
                            if str_c_vec is not None
                            else None
                        )
                    )
                    kw_sc: dict[str, Any] = dict(
                        s=s_vec[mask] if s_vec is not None else grp_s,
                        color=grp_color if sub_c is None else None,
                        c=sub_c,
                        marker=grp_mk,
                        edgecolor=grp_ec,
                        edgewidth=grp_ew,
                        alpha=grp_alpha,
                        label=grp_label if not labeled else None,
                        zorder=zorder,
                        absolute_size=True,
                    )
                    if global_mappable is not None and c_is_1d:
                        if (
                            global_mappable.colormap in ref_ax._registered_cmaps
                            and global_mappable.colormap not in ax._registered_cmaps
                        ):
                            ax._registered_cmaps[global_mappable.colormap] = (
                                ref_ax._registered_cmaps[global_mappable.colormap]
                            )
                        extra_cmap = {
                            "cmap": global_mappable.colormap,
                            "vmin": global_mappable.vmin,
                            "vmax": global_mappable.vmax,
                            "norm": global_mappable.norm,
                            "levels": global_mappable.levels,
                            "extend": global_mappable.extend,
                            "discrete": cmap_opts["discrete"],
                        }
                    elif raw_cmap is not None or cmap_opts["cmap_kw"] is not None:
                        extra_cmap = {
                            "cmap": raw_cmap,
                            "vmin": vmin,
                            "vmax": vmax,
                            **{
                                k: (
                                    None
                                    if k == "norm" and cmap_opts["vcenter"] is not None
                                    else cmap_opts[k]
                                )
                                for k in (
                                    "cmap_kw",
                                    "vcenter",
                                    "norm",
                                    "norm_kw",
                                    "levels",
                                    "values",
                                    "discrete",
                                    "extend",
                                )
                            },
                        }
                    else:
                        extra_cmap = {}
                    kw_sc.update({k: v for k, v in extra_cmap.items() if v is not None})
                    ax.scatter(x_arr[mask], y_arr[mask], **kw_sc)
                    self._record_unbroken_values(x_arr[mask], y_arr[mask])
                    labeled = emitted = True

            self._sync_unbroken_limits()
            if grp_label is not None and not emitted:
                empty = np.empty(0, dtype=np.float64)
                ref_ax._handle.add_scatter(
                    ref_ax._id,
                    empty,
                    empty,
                    sizes=grp_s if np.isscalar(grp_s) else default_ms**2,
                    color=grp_color,
                    c_values=None,
                    colormap=None,
                    vmin=None,
                    vmax=None,
                    marker=grp_mk,
                    edgecolor=grp_ec,
                    edgewidth=grp_ew,
                    alpha=grp_alpha,
                    label=grp_label,
                    zorder=zorder,
                )

        if global_mappable is not None:
            self._last_mappable = global_mappable
            if colorbar:
                self.colorbar(global_mappable, **(colorbar_kw or {}))
        if legend:
            self.legend(**(legend_kw or {}))
        if global_mappable is not None:
            return global_mappable
        return _ArtistHandle(
            ref_ax,
            kind="marker",
            label=eff_label if isinstance(eff_label, str) else None,
            color=last_color,
            edgecolor=resolved_ec,
            sizes=global_s,
            alpha=eff_alpha,
        )

    def fill_between(
        self,
        x: Any = None,
        y1: Any = None,
        y2: Any = 0.0,
        *,
        where: Any = None,
        data: Any = None,
        hue: Any = None,
        by: Any = None,
        color: Any = None,
        alpha: float | None = 0.35,
        step: str | None = None,
        label: Any = None,
        zorder: int | None = None,
        legend: Any = None,
        legend_kw: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> BrokenAxes:
        """Fill shaded bands between ``(x, y1)`` and ``(x, y2)`` across broken segments.

        Parameters
        ----------
        x : array-like, str, DataFrame, or None, optional
            1D x-axis coordinates (or a column name in ``data``, or a tabular
            DataFrame when ``data`` is omitted).
        y1 : array-like, str, or None, optional
            1D first y-boundary curve (or column name in ``data``).
        y2 : float, array-like, or str, default 0.0
            Scalar baseline or 1D second y-boundary curve matching ``x`` (or
            column name in ``data``).
        where : array-like of bool, str, or None, optional
            Optional boolean mask restricting filled intervals to where
            ``where`` is ``True``.
        data : DataFrame, Mapping, or None, optional
            Optional tabular dataset used to resolve string column names.
        hue : array-like, str, or None, optional
            Optional categorical grouping variable splitting bands by group.
        by : array-like, str, or None, optional
            Alias for ``hue`` accepting a 1D categorical array or column name
            in ``data`` to split shaded bands into distinct colored groups.
        color : str, tuple, or None, optional
            Fill color overriding the broken-axes color cycle.
        alpha : float or None, default 0.35
            Fill opacity in ``[0, 1]``.
        step : {'pre', 'post', 'mid'} or None, optional
            Optional step-function interpolation mode for band boundaries.
        label : str or None, optional
            Deduplicated legend label string (or sequence of labels for grouped
            bands) identifying the shaded region across all broken panels.
        zorder : int or None, optional
            Drawing order for the filled polygon(s).
        legend : bool, str, or None, optional
            When truthy, attach a unified legend via :meth:`legend`.
        legend_kw : dict or None, optional
            Additional keyword arguments forwarded to :meth:`legend`.
        **kwargs : Any
            Additional Plotato fill styling arguments (such as ``edgecolor``,
            ``edgewidth``, ``hatch``, ``negpos``, ``negcolor``, ``poscolor``,
            or ``stack``).

        Returns
        -------
        BrokenAxes
            This :class:`BrokenAxes` instance for fluent chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> from plotato.sci_proj import broken_axes
        >>> x = np.concatenate([np.linspace(0.0, 5.0, 50), np.linspace(25.0, 30.0, 50)])
        >>> mu = np.where(x < 10.0, 1.2 + 0.4 * np.sin(x), 0.6 + 0.25 * np.cos(x - 25.0))
        >>> sigma = 0.18 * np.ones_like(x)
        >>> bax = broken_axes(xlims=[(0.0, 5.0), (25.0, 30.0)], refwidth=4.6)
        >>> bax.fill_between(x, mu - sigma, mu + sigma, color="#0284c7", alpha=0.25, label="95% CI")
        >>> bax.plot(x, mu, color="#0284c7", linewidth=1.8, label="Mean")
        >>> bax.format(xlabel="Day ($t$, d)", ylabel="Concentration ($c$, mg/L)", legend="ur")
        >>> bax.save("broken_axes_fill_between.svg")
        """
        kw = dict(kwargs)
        if data is None and x is not None and _is_tabular_data_obj(x):
            data, x = x, None

        eff_alpha = 0.35 if alpha is None else float(alpha)
        eff_ew = _pop_alias(kw, "edgewidth", "linewidth", "lw")
        eff_label = first_not_none(kw.pop("labels", None), label)
        edgecolor, hatch = kw.pop("edgecolor", None), kw.pop("hatch", None)
        negpos = bool(kw.pop("negpos", False))
        negcolor, poscolor = kw.pop("negcolor", None), kw.pop("poscolor", None)
        is_stacked = bool(kw.pop("stack", False) or kw.pop("stacked", False))
        colors = kw.pop("colors", None)
        call_entries = self._resolve_call_cycle(
            kw.pop("cycle", None), kw.pop("cycle_kw", None)
        )

        resolved_color: Any = color
        if resolved_color is None:
            eff_fc = _pop_alias(kw, "facecolor", "fc")
            if (
                isinstance(eff_fc, (tuple, list))
                and len(eff_fc) in (3, 4)
                and all(isinstance(v, (int, float, np.number)) for v in eff_fc)
            ):
                resolved_color = rgba_to_hex(
                    tuple(float(v) for v in eff_fc[:3]), include_alpha=False
                )
                if len(eff_fc) == 4:
                    eff_alpha = float(eff_fc[3])
            else:
                resolved_color = eff_fc
        else:
            resolved_color = _coerce_single_color(resolved_color)

        call_colors: list[str] | None = (
            [str(e["color"]) for e in call_entries if "color" in e]
            if call_entries is not None
            else (
                [colors]
                if isinstance(colors, str)
                else (
                    [str(v) for v in colors]
                    if isinstance(colors, Sequence)
                    else (
                        [str(v) for v in resolved_color]
                        if isinstance(resolved_color, (list, tuple))
                        else None
                    )
                )
            )
        )

        def _pick_color(idx: int) -> str:
            if isinstance(resolved_color, str):
                return resolved_color
            return (
                call_colors[idx % len(call_colors)]
                if call_colors
                else self._next_cycle_color()
            )

        def _emit_fill(
            ax: Axes,
            rx: np.ndarray,
            ry1: np.ndarray,
            ry2: np.ndarray,
            b_col: str | None,
            b_lbl: str | None,
        ) -> None:
            ax._handle.add_fill_between(
                ax._id,
                rx,
                ry1,
                y2=ry2,
                color=b_col,
                alpha=eff_alpha,
                edgecolor=edgecolor,
                edgewidth=eff_ew,
                label=b_lbl,
                zorder=zorder,
                hatch=hatch,
            )

        def _emit_band(
            x_arr: np.ndarray,
            y1_arr: np.ndarray,
            y2_arr: np.ndarray,
            *,
            band_color: str | None,
            band_label: str | None,
            where_arr: Any = None,
        ) -> None:
            if not (x_arr.size and y1_arr.size and y2_arr.size):
                return
            if not (x_arr.size == y1_arr.size == y2_arr.size):
                raise ValueError(
                    f"fill_between arrays must match in length, got x={x_arr.size}, y1={y1_arr.size}, y2={y2_arr.size}"
                )
            valid = np.isfinite(x_arr) & np.isfinite(y1_arr) & np.isfinite(y2_arr)
            if where_arr is not None:
                valid &= np.broadcast_to(np.asarray(where_arr, dtype=bool), x_arr.shape)
            empty = np.empty(0, dtype=np.float64)
            if not np.any(valid):
                if band_label is not None:
                    _emit_fill(
                        self.axs[0, 0], empty, empty, empty, band_color, band_label
                    )
                return

            if step is not None:
                xw, y1w, y2w = _expand_step_runs(
                    x_arr, y1_arr, y2_arr, valid=valid, mode=str(step), min_run=2
                )
            else:
                xw = np.where(valid, x_arr, np.nan)
                y1w = np.where(valid, y1_arr, np.nan)
                y2w = np.where(valid, y2_arr, np.nan)

            col_bands = (
                [
                    (
                        np.asarray(p1[0], dtype=np.float64),
                        np.asarray(p1[1], dtype=np.float64),
                        np.asarray(p2[1], dtype=np.float64),
                    )
                    for p1, p2 in zip(
                        split_xy_segments(xw, y1w, self._x_tuples),
                        split_xy_segments(xw, y2w, self._x_tuples),
                    )
                ]
                if self._x_tuples is not None
                else [(xw, y1w, y2w)]
            )

            labeled = False
            for c_idx, (bx, by1, by2) in enumerate(col_bands):
                if bx.size == 0:
                    continue
                for s_i, e_i in finite_runs(
                    np.isfinite(bx) & np.isfinite(by1) & np.isfinite(by2)
                ):
                    if e_i - s_i < 2:
                        continue
                    rx, ry1, ry2 = bx[s_i:e_i], by1[s_i:e_i], by2[s_i:e_i]
                    lo_v = float(np.min(np.minimum(ry1, ry2)))
                    hi_v = float(np.max(np.maximum(ry1, ry2)))
                    for r in range(self._nrows):
                        if self.ylims is not None:
                            y_lo, y_hi = self.ylims[r].bounds
                            if hi_v < y_lo or lo_v > y_hi:
                                continue
                        _emit_fill(
                            self.axs[r, c_idx],
                            rx,
                            ry1,
                            ry2,
                            band_color,
                            band_label if not labeled else None,
                        )
                        self._record_unbroken_values(rx, ry1)
                        self._record_unbroken_values(None, ry2)
                        labeled = True
            self._sync_unbroken_limits()
            if band_label is not None and not labeled:
                _emit_fill(self.axs[0, 0], empty, empty, empty, band_color, band_label)

        if hue is not None or by is not None:
            gx_all, gy1_all = extract_xy(data=data, x=x, y=y1)
            gy2_all: np.ndarray | None = None
            if isinstance(y2, str) and data is not None:
                _, raw_y2 = extract_xy(data=data, x=x, y=y2)
                if raw_y2 is not None:
                    gy2_all = _to_float_array(
                        to_numeric_or_categorical(raw_y2)[0]
                    ).ravel()
            elif not np.isscalar(y2):
                gy2_all = _to_float_array(to_numeric_or_categorical(y2)[0]).ravel()

            hue_arr = extract_1d_values(
                data=data, key_or_values=first_not_none(hue, by)
            )
            x_all_f: np.ndarray | None = None
            y1_all_f: np.ndarray | None = None
            x_cats = y1_cats = None
            x_dt = y1_dt = False
            if gx_all is not None:
                x_n, x_cats, x_dt = to_numeric_or_categorical(gx_all)
                x_all_f = _to_float_array(x_n).ravel()
            if gy1_all is not None:
                y1_n, y1_cats, y1_dt = to_numeric_or_categorical(gy1_all)
                y1_all_f = _to_float_array(y1_n).ravel()
            self._sync_axis_types(x_cats, y1_cats, x_dt, y1_dt)

            where_b = (
                np.broadcast_to(np.asarray(where, dtype=bool), (int(hue_arr.size),))
                if where is not None
                else None
            )
            for idx, (lvl, mask) in enumerate(_hue_group_masks(hue_arr)):
                n_m = int(mask.sum())
                sx = (
                    x_all_f[mask]
                    if x_all_f is not None
                    else np.arange(n_m, dtype=np.float64)
                )
                sy1 = (
                    y1_all_f[mask]
                    if y1_all_f is not None
                    else np.zeros(n_m, dtype=np.float64)
                )
                sy2 = (
                    gy2_all[mask]
                    if gy2_all is not None
                    else np.full(sx.size, float(y2), dtype=np.float64)
                )
                _emit_band(
                    sx,
                    sy1,
                    sy2,
                    band_color=_pick_color(idx),
                    band_label=str(lvl),
                    where_arr=where_b[mask] if where_b is not None else None,
                )
            if legend:
                self.legend(**(legend_kw or {}))
            return self

        raw_y1 = y1
        if y1 is None and data is None:
            raw_y1 = x
            y_probe = np.asarray(raw_y1)
            x = np.arange(
                y_probe.shape[0] if y_probe.ndim >= 1 else 1, dtype=np.float64
            )

        if data is None and raw_y1 is not None and np.asarray(raw_y1).ndim == 2:
            y_2d = _to_float_array(raw_y1)
            x_num, x_cats, x_dt = to_numeric_or_categorical(x)
            self._sync_axis_types(x_cats, None, x_dt, False)
            mat = (
                y_2d
                if y_2d.shape[0] == x_num.size
                else (y_2d.T if y_2d.shape[1] == x_num.size else y_2d)
            )
            col_labels = _resolve_2d_labels(raw_y1, eff_label, mat.shape[1])
            base = (
                np.full(x_num.size, float(y2), dtype=np.float64)
                if np.isscalar(y2)
                else np.broadcast_to(
                    _to_float_array(to_numeric_or_categorical(y2)[0]), (x_num.size,)
                ).copy()
            )
            cum, x_f = base.copy(), _to_float_array(x_num)
            for ci in range(mat.shape[1]):
                vals = mat[:, ci]
                if is_stacked:
                    y_lo, cum = cum.copy(), cum + vals
                    y_hi = cum.copy()
                else:
                    y_lo, y_hi = base, vals
                _emit_band(
                    x_f,
                    y_hi,
                    y_lo,
                    band_color=_pick_color(ci),
                    band_label=col_labels[ci] if ci < len(col_labels) else None,
                    where_arr=where,
                )
            if legend:
                self.legend(**(legend_kw or {}))
            return self

        gx, gy1 = extract_xy(data=data, x=x, y=raw_y1)
        if gx is None or gy1 is None:
            raise ValueError("fill_between() requires x and y1")
        gy2 = (
            extract_1d_values(data=data, key_or_values=y2)
            if (data is not None and isinstance(y2, str))
            else y2
        )
        x_num, x_cats, x_dt = to_numeric_or_categorical(gx)
        y1_num, _, y_dt = to_numeric_or_categorical(gy1)
        if len(y1_num) == 1 and len(x_num) > 1:
            y1_num = np.full(len(x_num), float(y1_num[0]), dtype=np.float64)
        self._sync_axis_types(x_cats, None, x_dt, y_dt)

        x_f, y1_f = _to_float_array(x_num).ravel(), _to_float_array(y1_num).ravel()
        y2_f = (
            np.full(x_f.shape, float(gy2), dtype=np.float64)
            if np.isscalar(gy2)
            else np.broadcast_to(
                _to_float_array(to_numeric_or_categorical(gy2)[0]).ravel(), x_f.shape
            ).copy()
        )
        single_lbl = str(eff_label) if eff_label is not None else None

        if negpos:
            pos_col, neg_col = poscolor or "#d62728", negcolor or "#1f77b4"
            base_valid = np.isfinite(x_f) & np.isfinite(y1_f) & np.isfinite(y2_f)
            if where is not None:
                base_valid &= np.broadcast_to(np.asarray(where, dtype=bool), x_f.shape)
            pos_lbl_used = False
            for s_i, e_i in finite_runs(base_valid):
                if e_i - s_i < 2:
                    continue
                pos_runs, neg_runs = split_negpos_runs(
                    x_f[s_i:e_i], y1_f[s_i:e_i], y2_f[s_i:e_i]
                )
                for px, py1, py2 in pos_runs:
                    _emit_band(
                        px,
                        py1,
                        py2,
                        band_color=pos_col,
                        band_label=single_lbl if not pos_lbl_used else None,
                    )
                    pos_lbl_used = True
                for nx, ny1, ny2 in neg_runs:
                    _emit_band(nx, ny1, ny2, band_color=neg_col, band_label=None)
        else:
            _emit_band(
                x_f,
                y1_f,
                y2_f,
                band_color=_pick_color(0),
                band_label=single_lbl,
                where_arr=where,
            )

        if legend:
            self.legend(**(legend_kw or {}))
        return self

    def _emit_ref(
        self,
        kind: str,
        *coords: Any,
        span_min: float,
        span_max: float,
        label: str | None,
        kwargs: dict[str, Any],
    ) -> BrokenAxes:
        is_h = kind in ("axhline", "axhspan")
        is_span = kind in ("axhspan", "axvspan")
        kw = dict(kwargs)
        if not is_span:
            kw["color"] = _coerce_single_color(_pop_alias(kw, "color", "c"))
            kw["linewidth"] = _pop_alias(kw, "linewidth", "lw")
            kw["linestyle"] = _pop_alias(kw, "linestyle", "ls")

        vals = [coerce_coord_scalar(c) for c in coords]
        if not all(math.isfinite(v) for v in vals):
            return self
        lo_v, hi_v = (min(vals), max(vals)) if is_span else (vals[0], vals[0])
        segs = self.ylims if is_h else self.xlims
        spans = self._spans("x" if is_h else "y", span_min, span_max)
        s0_key, s1_key = ("xmin", "xmax") if is_h else ("ymin", "ymax")

        labeled = False
        for i in range(self._nrows if is_h else self._ncols):
            if segs is not None:
                s_lo, s_hi = segs[i].bounds
                if is_span:
                    if hi_v < s_lo or lo_v > s_hi:
                        continue
                    call_coords: tuple[float, ...] = (max(lo_v, s_lo), min(hi_v, s_hi))
                else:
                    if not segs[i].contains(lo_v):
                        continue
                    call_coords = (lo_v,)
            else:
                call_coords = (lo_v, hi_v) if is_span else (lo_v,)
            for j, s0, s1 in spans:
                ax = self.axs[i, j] if is_h else self.axs[j, i]
                getattr(ax, kind)(
                    *call_coords,
                    **{s0_key: s0, s1_key: s1},
                    label=label if not labeled else None,
                    **kw,
                )
                if is_h:
                    self._record_unbroken_values(None, call_coords)
                else:
                    self._record_unbroken_values(call_coords, None)
                labeled = True
        self._sync_unbroken_limits()
        return self

    def axhline(
        self,
        y: Any = 0.0,
        xmin: float = 0.0,
        xmax: float = 1.0,
        *,
        label: str | None = None,
        **kwargs: Any,
    ) -> BrokenAxes:
        """Add a horizontal reference line across matching Y segments and all X segments.

        Parameters
        ----------
        y : float or sequence of float, default 0.0
            Y-coordinate(s) in data units where horizontal guide line(s) are
            drawn (emitted only in rows whose Y segment contains ``y``).
        xmin : float, default 0.0
            Starting horizontal fraction in ``[0, 1]`` within each matched panel.
        xmax : float, default 1.0
            Ending horizontal fraction in ``[0, 1]`` within each matched panel.
        label : str or None, optional
            Deduplicated legend label for the reference line.
        **kwargs : Any
            Additional line styling arguments forwarded to ``ax.axhline()``
            (such as ``color``, ``linestyle``, ``linewidth``, ``alpha``).

        Returns
        -------
        BrokenAxes
            This :class:`BrokenAxes` instance for fluent chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> from plotato.sci_proj import broken_axes
        >>> x = np.linspace(0.0, 10.0, 80)
        >>> y = np.where(x < 6.0, 1.5 + 0.3 * np.sin(x), 42.0 + 1.8 * np.cos(x))
        >>> bax = broken_axes(ylims=[(0.0, 4.0), (38.0, 46.0)], refwidth=4.2)
        >>> bax.plot(x, y, color="#1d4ed8")
        >>> bax.axhline(42.0, color="#dc2626", linestyle="--", label="Alert threshold")
        >>> bax.format(xlabel="Sample ($n$)", ylabel="Intensity ($I$)", legend="ur")
        >>> bax.save("broken_axes_axhline.svg")
        """
        return self._emit_ref(
            "axhline", y, span_min=xmin, span_max=xmax, label=label, kwargs=kwargs
        )

    def axvline(
        self,
        x: Any = 0.0,
        ymin: float = 0.0,
        ymax: float = 1.0,
        *,
        label: str | None = None,
        **kwargs: Any,
    ) -> BrokenAxes:
        """Add a vertical reference line across matching X segments and all Y segments.

        Parameters
        ----------
        x : float or sequence of float, default 0.0
            X-coordinate(s) in data units where vertical guide line(s) are
            drawn (emitted only in columns whose X segment contains ``x``).
        ymin : float, default 0.0
            Starting vertical fraction in ``[0, 1]`` within each matched panel.
        ymax : float, default 1.0
            Ending vertical fraction in ``[0, 1]`` within each matched panel.
        label : str or None, optional
            Deduplicated legend label for the reference line.
        **kwargs : Any
            Additional line styling arguments forwarded to ``ax.axvline()``
            (such as ``color``, ``linestyle``, ``linewidth``, ``alpha``).

        Returns
        -------
        BrokenAxes
            This :class:`BrokenAxes` instance for fluent chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> from plotato.sci_proj import broken_axes
        >>> t = np.concatenate([np.linspace(0.0, 8.0, 50), np.linspace(50.0, 60.0, 50)])
        >>> y = np.exp(-0.15 * t) + 0.1 * np.sin(t)
        >>> bax = broken_axes(xlims=[(0.0, 8.0), (50.0, 60.0)], refwidth=4.6)
        >>> bax.plot(t, y, color="#0f766e")
        >>> bax.axvline(4.0, color="#b45309", linestyle="--", label="Stimulus onset")
        >>> bax.format(xlabel="Time ($t$, s)", ylabel="Amplitude ($A$)", legend="ur")
        >>> bax.save("broken_axes_axvline.svg")
        """
        return self._emit_ref(
            "axvline", x, span_min=ymin, span_max=ymax, label=label, kwargs=kwargs
        )

    def axhspan(
        self,
        ymin: Any,
        ymax: Any,
        xmin: float = 0.0,
        xmax: float = 1.0,
        *,
        label: str | None = None,
        **kwargs: Any,
    ) -> BrokenAxes:
        """Add a horizontal shaded span across matching Y segments and all X segments.

        Parameters
        ----------
        ymin : float or sequence of float
            Lower y-bound(s) of the horizontal shaded band(s) in data units.
        ymax : float or sequence of float
            Upper y-bound(s) of the horizontal shaded band(s) in data units.
        xmin : float, default 0.0
            Starting horizontal fraction in ``[0, 1]`` within each panel.
        xmax : float, default 1.0
            Ending horizontal fraction in ``[0, 1]`` within each panel.
        label : str or None, optional
            Deduplicated legend label for the shaded span.
        **kwargs : Any
            Additional patch styling arguments forwarded to ``ax.axhspan()``
            (such as ``color``, ``facecolor``, ``alpha``, ``edgecolor``).

        Returns
        -------
        BrokenAxes
            This :class:`BrokenAxes` instance for fluent chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> from plotato.sci_proj import broken_axes
        >>> x = np.linspace(0.0, 12.0, 60)
        >>> y = np.where(x < 6.0, 2.0 + 0.4 * np.cos(x), 48.0 + 1.5 * np.sin(x))
        >>> bax = broken_axes(ylims=[(0.0, 5.0), (44.0, 52.0)], refwidth=4.2)
        >>> bax.axhspan(46.0, 50.0, color="#f59e0b", alpha=0.22, label="Target band")
        >>> bax.plot(x, y, color="#1d4ed8")
        >>> bax.format(xlabel="Run index ($k$)", ylabel="Yield ($Y$, %)", legend="ur")
        >>> bax.save("broken_axes_axhspan.svg")
        """
        return self._emit_ref(
            "axhspan",
            ymin,
            ymax,
            span_min=xmin,
            span_max=xmax,
            label=label,
            kwargs=kwargs,
        )

    def axvspan(
        self,
        xmin: Any,
        xmax: Any,
        ymin: float = 0.0,
        ymax: float = 1.0,
        *,
        label: str | None = None,
        **kwargs: Any,
    ) -> BrokenAxes:
        """Add a vertical shaded span across matching X segments and all Y segments.

        Parameters
        ----------
        xmin : float or sequence of float
            Lower x-bound(s) of the vertical shaded band(s) in data units.
        xmax : float or sequence of float
            Upper x-bound(s) of the vertical shaded band(s) in data units.
        ymin : float, default 0.0
            Starting vertical fraction in ``[0, 1]`` within each panel.
        ymax : float, default 1.0
            Ending vertical fraction in ``[0, 1]`` within each panel.
        label : str or None, optional
            Deduplicated legend label for the shaded span.
        **kwargs : Any
            Additional patch styling arguments forwarded to ``ax.axvspan()``
            (such as ``color``, ``facecolor``, ``alpha``, ``edgecolor``).

        Returns
        -------
        BrokenAxes
            This :class:`BrokenAxes` instance for fluent chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> from plotato.sci_proj import broken_axes
        >>> t = np.concatenate([np.linspace(0.0, 10.0, 50), np.linspace(40.0, 50.0, 50)])
        >>> y = 1.2 + 0.5 * np.sin(0.8 * t)
        >>> bax = broken_axes(xlims=[(0.0, 10.0), (40.0, 50.0)], refwidth=4.6)
        >>> bax.axvspan(2.0, 5.0, color="#10b981", alpha=0.20, label="Pulse window")
        >>> bax.plot(t, y, color="#1d4ed8")
        >>> bax.format(xlabel="Time ($t$, ms)", ylabel="Current ($I$, nA)", legend="ur")
        >>> bax.save("broken_axes_axvspan.svg")
        """
        return self._emit_ref(
            "axvspan",
            xmin,
            xmax,
            span_min=ymin,
            span_max=ymax,
            label=label,
            kwargs=kwargs,
        )

    # ------------------------------------------------------------------
    # Formatting, Guides, and Output
    # ------------------------------------------------------------------

    def _clear_owned_slashes(self) -> None:
        if not any(self._owned_slashes.values()):
            return
        spec_doc = json.loads(self.fig._handle.spec_meta_json())
        for ax in self.axs.flat:
            owned = self._owned_slashes.get(ax._id)
            if not owned:
                continue
            ax_doc = _find_ax_spec_by_id(spec_doc, ax._id)
            if not isinstance(ax_doc, dict):
                continue
            anns = ax_doc.get("annotations")
            if not isinstance(anns, list) or not anns:
                continue
            remaining = list(owned)
            remove_indices: list[int] = []
            for idx, ann in enumerate(anns):
                matched_idx = next(
                    (i for i, target in enumerate(remaining) if ann == target),
                    None,
                )
                if matched_idx is not None:
                    remaining.pop(matched_idx)
                    remove_indices.append(idx)
            if remove_indices:
                self.fig._handle.remove_axes_annotations_at(ax._id, remove_indices)
        self._owned_slashes = {ax._id: [] for ax in self.axs.flat}

    def _reapply_broken_spines_and_ticks(self) -> None:
        self._clear_owned_slashes()
        self._owned_slashes = _configure_broken_grid_with_options(
            self.fig._handle,
            self.axs,
            self._x_tuples,
            self._y_tuples,
            slash_d=self._diagonal_slash_size,
            tilt=self._tilt,
            despine=None,
            apply_ratios=False,
        )

    def _apply_axis_format_guards(
        self, kw: dict[str, Any], axis: str, per_panel_kw: list[list[dict[str, Any]]]
    ) -> dict[str, Any]:
        is_x = axis == "x"
        segs = self.xlims if is_x else self.ylims
        if segs is None:
            return {}

        for lim_key in (f"{axis}lim", f"{axis}min", f"{axis}max", f"{axis}bounds"):
            if kw.get(lim_key) is not None and not isinstance(kw[lim_key], dict):
                raise ValueError(
                    f"Cannot pass a single {lim_key!r} to BrokenAxes with broken {axis.upper()} segments; "
                    f"pass a per-axes dict or configure {axis}lims at creation."
                )

        for rev_key in (f"{axis}reverse", f"invert_{axis}"):
            if kw.get(rev_key) is not None and not isinstance(kw[rev_key], dict):
                rev_flag = bool(kw[rev_key])
                if len(segs) == 1:
                    seg = segs[0]
                    if rev_flag != seg.is_descending:
                        flipped = AxisSegment(seg.hi, seg.lo, seg.weight)
                        if is_x:
                            self.xlims, self._x_tuples = (
                                (flipped,),
                                [flipped.to_rust_tuple()],
                            )
                        else:
                            self.ylims, self._y_tuples = (
                                (flipped,),
                                [flipped.to_rust_tuple()],
                            )
                elif not all(s.is_descending == rev_flag for s in segs):
                    raise ValueError(
                        f"Cannot toggle {rev_key!r}={rev_flag!r} across multi-segment broken {axis.upper()} axes "
                        f"after creation; pass descending segments to broken_axes({axis}lims=...)."
                    )

        tk_key, tkl_key = f"{axis}ticks", f"{axis}ticklabels"
        raw_t = kw.get(tk_key)
        if raw_t is not None and not isinstance(raw_t, (dict, int, float, np.number)):
            t_vals = [coerce_coord_scalar(v) for v in raw_t]
            kw.pop(tk_key)
            tl_seq: list[Any] | None = None
            raw_tl = kw.get(tkl_key)
            if isinstance(raw_tl, Sequence) and not isinstance(raw_tl, (str, bytes)):
                tl_seq = list(raw_tl)
                if len(tl_seq) != len(t_vals):
                    raise ValueError(
                        f"{tkl_key} length ({len(tl_seq)}) must match {tk_key} length ({len(t_vals)})"
                    )
                kw.pop(tkl_key)
            for idx, seg in enumerate(segs):
                match = [i for i, v in enumerate(t_vals) if seg.contains(v)]
                seg_t = [t_vals[i] for i in match]
                seg_tl = [tl_seq[i] for i in match] if tl_seq is not None else None
                for other in range(self._nrows if is_x else self._ncols):
                    cell = (
                        per_panel_kw[other][idx] if is_x else per_panel_kw[idx][other]
                    )
                    cell[tk_key] = seg_t
                    if seg_tl is not None:
                        cell[tkl_key] = seg_tl

        outer_keys = _Y_INTERIOR_TICK_KEYS if is_x else _X_INTERIOR_TICK_KEYS
        if not ((self._ncols > 1) if is_x else (self._nrows > 1)):
            return {}
        return {
            k: kw.pop(k)
            for k in list(kw)
            if k in outer_keys and not isinstance(kw[k], dict)
        }

    def format(self, **kwargs: Unpack[FigureFormatKwargs]) -> BrokenAxes:
        """Format the broken-axis figure and broadcast options cleanly across panels.

        Routes figure-level titles/labels (``xlabel``, ``ylabel``, ``title``,
        ``suptitle``) cleanly across outer edges while protecting inner broken
        spines, diagonal break slashes, and segment limits from accidental
        overwrites.

        Parameters
        ----------
        **kwargs : Any
            Plotato ``Figure.format`` and ``Axes.format`` keyword options such
            as ``xlabel``, ``ylabel``, ``title``, ``suptitle``, ``grid``,
            ``xscale``, ``yscale``, ``xlim``/``ylim`` (for unbroken axes or
            per-panel dicts), ``xticks``/``yticks``, ``spines``, ``legend``,
            and ``legend_kw``.

        Returns
        -------
        BrokenAxes
            This :class:`BrokenAxes` instance for fluent chaining.

        Raises
        ------
        ValueError
            If figure-global layout options are passed on an embedded
            :class:`BrokenAxes` or if a single scalar ``xlim``/``ylim`` is
            passed for an already broken axis.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> from plotato.sci_proj import broken_axes
        >>> x = np.concatenate([np.linspace(0.0, 6.0, 40), np.linspace(40.0, 50.0, 40)])
        >>> y = np.sin(x) + 1.5
        >>> bax = broken_axes(xlims=[(0.0, 6.0), (40.0, 50.0)], refwidth=4.6)
        >>> bax.plot(x, y, color="#2563eb")
        >>> bax.format(
        ...     xlabel="Elapsed time ($t$, s)",
        ...     ylabel="Fluorescence ($F$, a.u.)",
        ...     title="Formatted Broken-Axis Time Series",
        ...     grid=True,
        ... )
        >>> bax.save("broken_axes_format.svg")
        """
        kw: dict[str, Any] = dict(kwargs)
        legend_arg = kw.pop("legend", None)
        legend_kw = kw.pop("legend_kw", None)

        for sup_k, lbl_k in (("supxlabel", "xlabel"), ("supylabel", "ylabel")):
            if sup_k in kw:
                val = kw.pop(sup_k)
                if val is not None and lbl_k not in kw:
                    kw[lbl_k] = val

        if self._host_ax is not None:
            forbidden = sorted(k for k in kw if k in _EMBEDDED_FORBIDDEN_FIGURE_KEYS)
            if forbidden:
                keys_str = ", ".join(repr(k) for k in forbidden)
                raise ValueError(
                    f"Global figure layout option(s) {keys_str} cannot be set on an embedded "
                    f"BrokenAxes; call fig.format(...) on the parent figure instead, or pass "
                    f"'wspace'/'hspace' to ax.broken_axis()."
                )
            mapping_abc = sorted(
                ak for ak in kw if ak in _HOST_ABC_KEYS and isinstance(kw[ak], Mapping)
            )
            if mapping_abc:
                keys_str = ", ".join(repr(k) for k in mapping_abc)
                raise ValueError(
                    f"Mapping-valued ABC option(s) {keys_str} cannot be set on an embedded "
                    f"BrokenAxes; pass a scalar value to label this slot."
                )
            host_kw: dict[str, Any] = {
                tk: kw.pop(tk)
                for tk in list(kw)
                if tk in _HOST_TITLE_KEYS and not isinstance(kw[tk], Mapping)
            }
            host_abc_kw = {ak: kw.pop(ak) for ak in list(kw) if ak in _HOST_ABC_KEYS}
            if "abc_loc" in host_abc_kw:
                abc_loc_val = host_abc_kw.pop("abc_loc")
                if "abcloc" not in host_abc_kw and abc_loc_val is not None:
                    host_abc_kw["abcloc"] = abc_loc_val
            if (
                "abcstyle" in host_abc_kw
                and host_abc_kw["abcstyle"] is not None
                and host_abc_kw.get("abc") in (None, True)
            ):
                host_abc_kw["abc"] = host_abc_kw["abcstyle"]
            host_kw.update(host_abc_kw)
            if host_kw:
                self._host_ax.format(**host_kw)
        else:
            fig_kw = {fk: kw.pop(fk) for fk in _FIGURE_FORMAT_KEYS if fk in kw}
            if (
                "title" in kw
                and "suptitle" not in fig_kw
                and "figtitle" not in fig_kw
                and isinstance(kw["title"], str)
            ):
                fig_kw["suptitle"] = kw.pop("title")
            if fig_kw:
                self.fig.format(**fig_kw)

        embedded_xlabel: str | None = None
        embedded_xlabel_pos: float | None = None
        embedded_ylabel: str | None = None
        embedded_ylabel_pos: float | None = None
        if self._host_ax is not None:
            if "xlabel" in kw and not isinstance(kw["xlabel"], dict):
                raw_xl = kw.pop("xlabel")
                if raw_xl is not None:
                    embedded_xlabel = str(raw_xl)
                    raw_xp = kw.pop("xlabel_pos", None)
                    w0 = self._col_widths[0] if self._col_widths else 1.0
                    embedded_xlabel_pos = (
                        float(raw_xp)
                        if raw_xp is not None
                        else (0.5 / w0 if w0 > 0.0 else 0.5)
                    )
            if "ylabel" in kw and not isinstance(kw["ylabel"], dict):
                raw_yl = kw.pop("ylabel")
                if raw_yl is not None:
                    embedded_ylabel = str(raw_yl)
                    raw_yp = kw.pop("ylabel_pos", None)
                    h0 = self._row_heights[0] if self._row_heights else 1.0
                    embedded_ylabel_pos = (
                        float(raw_yp)
                        if raw_yp is not None
                        else (1.0 - 0.5 / h0 if h0 > 0.0 else 0.5)
                    )

        scale_changed = False
        unbroken_partial_changed = False
        for axis, segs in (("x", self.xlims), ("y", self.ylims)):
            if segs is not None:
                continue
            lim_val = kw.get(f"{axis}lim")
            if lim_val is not None and not isinstance(lim_val, dict):
                lo_r, hi_r = lim_val[0], lim_val[1]
                if lo_r is not None:
                    setattr(
                        self, f"_user_unbroken_{axis}min", coerce_coord_scalar(lo_r)
                    )
                if hi_r is not None:
                    setattr(
                        self, f"_user_unbroken_{axis}max", coerce_coord_scalar(hi_r)
                    )
                if lo_r is None or hi_r is None:
                    kw.pop(f"{axis}lim")
                    if lo_r is not None:
                        kw.setdefault(f"{axis}min", lo_r)
                    if hi_r is not None:
                        kw.setdefault(f"{axis}max", hi_r)
                    unbroken_partial_changed = True
            min_val = kw.get(f"{axis}min")
            if min_val is not None and not isinstance(min_val, dict):
                setattr(self, f"_user_unbroken_{axis}min", coerce_coord_scalar(min_val))
                unbroken_partial_changed = True
            max_val = kw.get(f"{axis}max")
            if max_val is not None and not isinstance(max_val, dict):
                setattr(self, f"_user_unbroken_{axis}max", coerce_coord_scalar(max_val))
                unbroken_partial_changed = True

        if isinstance(kw.get("xscale"), str):
            new_xs = kw["xscale"].strip().lower()
            scale_changed = scale_changed or (new_xs != self._unbroken_xscale)
            self._unbroken_xscale = new_xs
        if isinstance(kw.get("yscale"), str):
            new_ys = kw["yscale"].strip().lower()
            scale_changed = scale_changed or (new_ys != self._unbroken_yscale)
            self._unbroken_yscale = new_ys

        per_panel_kw: list[list[dict[str, Any]]] = [
            [{} for _ in range(self._ncols)] for _ in range(self._nrows)
        ]
        y_outer_kw = self._apply_axis_format_guards(kw, "x", per_panel_kw)
        x_outer_kw = self._apply_axis_format_guards(kw, "y", per_panel_kw)

        reapply_spines = any(
            k in kw for k in ("spines", "xspineloc", "yspineloc", "xloc", "yloc")
        )
        if kw:
            self.axs.format(**kw)

        for r in range(self._nrows):
            for c_idx in range(self._ncols):
                cell_kw = dict(per_panel_kw[r][c_idx])
                if c_idx == 0 and y_outer_kw:
                    cell_kw.update(y_outer_kw)
                if r == self._nrows - 1 and x_outer_kw:
                    cell_kw.update(x_outer_kw)
                if cell_kw:
                    self.axs[r, c_idx].format(**cell_kw)

        if embedded_xlabel is not None:
            bl_ax = self.axs[self._nrows - 1, 0]
            bl_ax.format(xlabel=embedded_xlabel)
            if embedded_xlabel_pos is not None:
                bl_ax._handle.format_axes(bl_ax._id, xlabel_pos=embedded_xlabel_pos)
        if embedded_ylabel is not None:
            tl_ax = self.axs[0, 0]
            tl_ax.format(ylabel=embedded_ylabel)
            if embedded_ylabel_pos is not None:
                tl_ax._handle.format_axes(tl_ax._id, ylabel_pos=embedded_ylabel_pos)

        if reapply_spines:
            self._reapply_broken_spines_and_ticks()
        if scale_changed or unbroken_partial_changed:
            self._sync_unbroken_limits()
        if legend_arg:
            eff_lkw = dict(legend_kw) if isinstance(legend_kw, Mapping) else {}
            if isinstance(legend_arg, str):
                self.legend(loc=legend_arg, **eff_lkw)
            elif isinstance(legend_arg, Mapping):
                self.legend(**{**dict(legend_arg), **eff_lkw})
            else:
                self.legend(**eff_lkw)
        return self

    def set_xlabel(self, xlabel: str, **kwargs: Any) -> BrokenAxes:
        """Set the shared outer x-axis label across the bottom panels.

        Parameters
        ----------
        xlabel : str
            Shared x-axis label string (supports inline math such as
            ``"Time ($t$, s)"``).
        **kwargs : Any
            Additional formatting keywords forwarded to :meth:`format`.

        Returns
        -------
        BrokenAxes
            This :class:`BrokenAxes` instance for fluent chaining.
        """
        return self.format(xlabel=xlabel, **kwargs)

    def set_ylabel(self, ylabel: str, **kwargs: Any) -> BrokenAxes:
        """Set the shared outer y-axis label across the left panels.

        Parameters
        ----------
        ylabel : str
            Shared y-axis label string (supports inline math such as
            ``"Amplitude ($A$, mV)"``).
        **kwargs : Any
            Additional formatting keywords forwarded to :meth:`format`.

        Returns
        -------
        BrokenAxes
            This :class:`BrokenAxes` instance for fluent chaining.
        """
        return self.format(ylabel=ylabel, **kwargs)

    def set_title(self, label: str, **kwargs: Any) -> BrokenAxes:
        """Set the title above the broken-axis layout.

        Parameters
        ----------
        label : str
            Title text displayed above the broken-axis panels.
        **kwargs : Any
            Additional formatting keywords forwarded to :meth:`format`.

        Returns
        -------
        BrokenAxes
            This :class:`BrokenAxes` instance for fluent chaining.
        """
        return self.format(title=label, **kwargs)

    def legend(
        self,
        *args: Any,
        loc: LegendLoc | str | None = None,
        handles: Sequence[Any] | None = None,
        labels: Sequence[Any] | None = None,
        **kwargs: Any,
    ) -> Figure:
        """Add a unified legend collecting deduplicated entries across all broken panels.

        Parameters
        ----------
        *args : Any
            Optional Matplotlib-style positional arguments: ``(loc,)``,
            ``(handles,)``, ``(labels,)``, or ``(handles, labels)``.
        loc : LegendLoc, str, or None, optional
            Legend location (default ``'ur'``). Outer locations such as
            ``'t'``/``'top'``, ``'b'``/``'bottom'``, ``'l'``/``'left'``,
            ``'r'``/``'right'`` place a figure/slot-level legend; inner
            locations anchor to the matching corner sub-axes.
        handles : sequence of artist handles or None, optional
            Explicit handles to display instead of auto-collecting across all
            broken panels.
        labels : sequence of str or None, optional
            Explicit legend labels matching ``handles``.
        **kwargs : Any
            Additional legend styling keyword arguments forwarded to
            ``Figure.legend()`` (such as ``ncols``, ``frame``, ``title``).

        Returns
        -------
        Figure
            Parent :class:`Figure` instance with the unified legend attached.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> from plotato.sci_proj import broken_axes
        >>> x = np.concatenate([np.linspace(0.0, 5.0, 40), np.linspace(30.0, 35.0, 40)])
        >>> bax = broken_axes(xlims=[(0.0, 5.0), (30.0, 35.0)], refwidth=4.6)
        >>> bax.plot(x, np.exp(-0.2 * x), color="#1d4ed8", label="Control")
        >>> bax.plot(x, 0.7 * np.exp(-0.12 * x), color="#dc2626", label="Treated")
        >>> bax.legend(loc="ur", frame=True)
        >>> bax.save("broken_axes_legend.svg")
        """
        if len(args) == 1:
            a0 = args[0]
            if isinstance(a0, str):
                loc = loc if loc is not None else a0
            elif isinstance(a0, (_ArtistHandle, Mappable, Axes)):
                handles = [a0]
            elif (
                isinstance(a0, (list, tuple))
                and a0
                and not all(isinstance(v, str) for v in a0)
            ):
                handles = a0
            else:
                labels = a0
        elif len(args) == 2:
            handles, labels = args
        elif len(args) > 2:
            raise TypeError(
                f"legend() expected at most 2 positional arguments, got {len(args)}"
            )

        if handles is not None:
            handles = _flatten_legend_handles(handles)[0]

        eff_loc = str(loc if loc is not None else "ur")
        norm_loc = eff_loc.strip().lower().replace("_", " ")
        all_ids = [ax._id for ax in self.axs.flat]

        if norm_loc in _OUTER_LEGEND_LOCS:
            if self._host_ax is not None and "ax" not in kwargs:
                return self.fig.legend(
                    loc=eff_loc,
                    ax=self._host_ax,
                    handles=handles,
                    labels=labels,
                    axes_ids=all_ids,
                    **kwargs,
                )
            return self.fig.legend(
                loc=eff_loc, handles=handles, labels=labels, axes_ids=all_ids, **kwargs
            )

        rm, cm = self._nrows // 2, self._ncols // 2
        anchors = {
            "best": (0, -1),
            "ur": (0, -1),
            "upper right": (0, -1),
            "ul": (0, 0),
            "upper left": (0, 0),
            "lr": (-1, -1),
            "lower right": (-1, -1),
            "ll": (-1, 0),
            "lower left": (-1, 0),
            "uc": (0, cm),
            "upper center": (0, cm),
            "lc": (-1, cm),
            "lower center": (-1, cm),
            "cl": (rm, 0),
            "center left": (rm, 0),
            "cr": (rm, -1),
            "center right": (rm, -1),
            "c": (rm, cm),
            "center": (rm, cm),
        }
        ar, ac = anchors.get(norm_loc, (0, -1))
        return self.fig.legend(
            loc=eff_loc,
            ax=self.axs[ar, ac],
            handles=handles,
            labels=labels,
            axes_ids=all_ids,
            **kwargs,
        )

    def colorbar(
        self, mappable: Any = None, *, loc: LegendLoc | str = "r", **kwargs: Any
    ) -> Any:
        """Attach a shared colorbar to the broken-axis layout.

        Parameters
        ----------
        mappable : Mappable or None, optional
            Scalar :class:`Mappable` returned by :meth:`scatter`. Defaults to
            the most recent mappable created on this :class:`BrokenAxes`.
        loc : LegendLoc or str, default 'r'
            Outer side where the colorbar is placed (e.g. ``'r'``, ``'b'``,
            ``'t'``, ``'l'``).
        **kwargs : Any
            Additional keyword arguments forwarded to ``Figure.colorbar()``
            (such as ``label``, ``ticks``, ``width``).

        Returns
        -------
        Any
            Result returned by ``Figure.colorbar()``.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> from plotato.sci_proj import broken_axes
        >>> rng = np.random.default_rng(8)
        >>> x = np.concatenate([rng.uniform(0.0, 4.0, 25), rng.uniform(20.0, 24.0, 25)])
        >>> y = rng.normal(10.0, 2.0, 50)
        >>> bax = broken_axes(xlims=[(0.0, 4.0), (20.0, 24.0)], refwidth=4.6)
        >>> m = bax.scatter(x, y, c=y, cmap="viridis", s=38)
        >>> bax.colorbar(m, loc="r", label="Temperature ($T$, °C)")
        >>> bax.save("broken_axes_colorbar.svg")
        """
        if self._host_ax is not None and "ax" not in kwargs:
            kwargs = {**kwargs, "ax": self._host_ax}
        return self.fig.colorbar(
            first_not_none(mappable, self._last_mappable), loc=loc, **kwargs
        )

    def save(self, path: Any, **kwargs: Any) -> BrokenAxes:
        """Save the parent broken-axis figure to disk (SVG, PNG, PDF, TIFF, HTML, or Typst).

        Parameters
        ----------
        path : str or pathlib.Path
            Destination file path whose extension selects the output format.
        **kwargs : Any
            Additional export options forwarded to ``Figure.save()`` (such as
            ``dpi`` or ``backend``).

        Returns
        -------
        BrokenAxes
            This :class:`BrokenAxes` instance for fluent chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> from plotato.sci_proj import broken_axes
        >>> x = np.concatenate([np.linspace(0.0, 4.0, 30), np.linspace(16.0, 20.0, 30)])
        >>> bax = broken_axes(xlims=[(0.0, 4.0), (16.0, 20.0)], refwidth=4.4)
        >>> bax.plot(x, np.cos(0.5 * x) + 1.0, color="#0f766e")
        >>> bax.save("broken_axes_saved.svg")
        """
        self.fig.save(path, **kwargs)
        return self

    savefig = save

    def show(self, **kwargs: Any) -> BrokenAxes:
        """Display the parent broken-axis figure inline or in the native viewer.

        Parameters
        ----------
        **kwargs : Any
            Display options forwarded to ``Figure.show()`` (such as ``title``,
            ``window``, and ``block``).

        Returns
        -------
        BrokenAxes
            This :class:`BrokenAxes` instance for fluent chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> from plotato.sci_proj import broken_axes
        >>> x = np.concatenate([np.linspace(0.0, 4.0, 30), np.linspace(16.0, 20.0, 30)])
        >>> bax = broken_axes(xlims=[(0.0, 4.0), (16.0, 20.0)], refwidth=4.4)
        >>> bax.plot(x, np.sin(x) + 2.0, color="#1d4ed8")
        >>> bax.show(window=False)
        """
        self.fig.show(**kwargs)
        return self

    def to_svg(self, backend: str | None = None) -> str:
        """Render the parent broken-axis figure to an SVG string.

        Parameters
        ----------
        backend : str or None, optional
            Optional Plotato rendering backend name (e.g. ``'cpu'`` or
            ``'auto'``).

        Returns
        -------
        str
            Complete UTF-8 SVG document text.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> from plotato.sci_proj import broken_axes
        >>> x = np.concatenate([np.linspace(0.0, 5.0, 30), np.linspace(20.0, 25.0, 30)])
        >>> bax = broken_axes(xlims=[(0.0, 5.0), (20.0, 25.0)], refwidth=4.4)
        >>> bax.plot(x, np.exp(-0.1 * x), color="#2563eb")
        >>> svg_str = bax.to_svg(backend="cpu")
        """
        return self.fig._handle.to_svg_with_backend(backend)

    def to_png(self, dpi: float | None = None, backend: str | None = None) -> bytes:
        """Render the parent broken-axis figure to PNG bytes.

        Parameters
        ----------
        dpi : float or None, optional
            Output raster resolution in dots per inch. Defaults to the figure's
            configured DPI.
        backend : str or None, optional
            Optional Plotato rendering backend name (e.g. ``'cpu'``).

        Returns
        -------
        bytes
            Encoded PNG image bytes.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> from plotato.sci_proj import broken_axes
        >>> x = np.concatenate([np.linspace(0.0, 5.0, 30), np.linspace(20.0, 25.0, 30)])
        >>> bax = broken_axes(xlims=[(0.0, 5.0), (20.0, 25.0)], refwidth=4.4)
        >>> bax.plot(x, np.exp(-0.1 * x), color="#0f766e")
        >>> png_bytes = bax.to_png(dpi=150.0, backend="cpu")
        """
        return self.fig._handle.to_png_with_backend(dpi=dpi, backend=backend)

    def to_pdf(self, backend: str | None = None) -> bytes:
        """Render the parent broken-axis figure to vector PDF bytes.

        Parameters
        ----------
        backend : str or None, optional
            Optional Plotato rendering backend name (e.g. ``'cpu'``).

        Returns
        -------
        bytes
            Encoded vector PDF document bytes.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> from plotato.sci_proj import broken_axes
        >>> x = np.concatenate([np.linspace(0.0, 5.0, 30), np.linspace(20.0, 25.0, 30)])
        >>> bax = broken_axes(xlims=[(0.0, 5.0), (20.0, 25.0)], refwidth=4.4)
        >>> bax.plot(x, np.exp(-0.1 * x), color="#7c3aed")
        >>> pdf_bytes = bax.to_pdf(backend="cpu")
        """
        return self.fig._handle.to_pdf_with_backend(backend)

    def to_html(self) -> str:
        """Render the parent broken-axis figure as a standalone HTML snippet.

        Returns
        -------
        str
            Self-contained HTML markup embedding the rendered figure.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> from plotato.sci_proj import broken_axes
        >>> x = np.concatenate([np.linspace(0.0, 5.0, 30), np.linspace(20.0, 25.0, 30)])
        >>> bax = broken_axes(xlims=[(0.0, 5.0), (20.0, 25.0)], refwidth=4.4)
        >>> bax.plot(x, np.exp(-0.1 * x), color="#dc2626")
        >>> html_doc = bax.to_html()
        """
        return self.fig._handle.to_html()

    def to_typst(self) -> str:
        """Render the parent broken-axis figure to native Typst drawing markup.

        Returns
        -------
        str
            Typst source code representing the vector figure.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> from plotato.sci_proj import broken_axes
        >>> x = np.concatenate([np.linspace(0.0, 5.0, 30), np.linspace(20.0, 25.0, 30)])
        >>> bax = broken_axes(xlims=[(0.0, 5.0), (20.0, 25.0)], refwidth=4.4)
        >>> bax.plot(x, np.exp(-0.1 * x), color="#b45309")
        >>> typst_src = bax.to_typst()
        """
        return self.fig._handle.to_typst()


def _sync_python_axes_limits(
    axs: AxesGrid,
    x_segs: list[AxisSegment] | None,
    y_segs: list[AxisSegment] | None,
    *,
    x_dt: bool,
    y_dt: bool,
) -> None:
    def _apply_axis(ax: Axes, seg: AxisSegment, is_dt: bool, axis: str) -> None:
        lo, hi = seg.bounds
        if lo == hi:
            lo, hi = lo - 0.5, hi + 0.5
        ax._format_meta[f"{axis}lim"] = (lo, hi)
        setattr(ax, f"_user_{axis}lim", True)
        setattr(ax, f"_invert_{axis}", seg.is_descending)
        setattr(ax, f"_user_invert_{axis}", True)
        setattr(ax, f"_auto_inverted_{axis}", False)
        if is_dt:
            setattr(ax, f"_is_datetime_{axis}", True)
            ax._handle.format_axes(ax._id, **{f"{axis}scale": "datetime"})

    nrows, ncols = axs.shape
    for r in range(nrows):
        for c_idx in range(ncols):
            ax = axs[r, c_idx]
            if x_segs is not None:
                _apply_axis(ax, x_segs[c_idx], x_dt, "x")
            if y_segs is not None:
                _apply_axis(ax, y_segs[r], y_dt, "y")


def broken_axes(
    xlims: Sequence[SegmentInput] | np.ndarray | None = None,
    ylims: Sequence[SegmentInput] | np.ndarray | None = None,
    *,
    wspace: float | str = 0.05,
    hspace: float | str = 0.05,
    d: float | None = 0.015,
    diag_size: float | None = None,
    tilt: float | None = None,
    width_ratios: Sequence[float] | None = None,
    height_ratios: Sequence[float] | None = None,
    despine: bool | None = None,
    figsize: tuple[float | str, float | str] | None = None,
    size_in: tuple[float | str, float | str] | None = None,
    refwidth: float | str | None = None,
    refheight: float | str | None = None,
    refaspect: float | None = None,
    journal: str | None = None,
    dpi: float | None = None,
    theme: str | None = None,
    backend: BackendName | str | None = None,
    fig: Figure | None = None,
    xlabel: str | None = None,
    ylabel: str | None = None,
    title: str | None = None,
    suptitle: str | None = None,
    grid: bool | None = None,
    xscale: Any = None,
    yscale: Any = None,
    apply_ratios: bool = True,
    **subplot_kw: Any,
) -> BrokenAxes:
    """Create a broken or split-scale axes grid with automatic break markers.

    Constructs a synchronized grid of Plotato sub-axes for discontinuous X
    intervals, Y intervals, or both, hides interior spines/ticks, draws
    diagonal break slashes across each gap, and returns a :class:`BrokenAxes`
    wrapper supporting ``plot``, ``scatter``, ``fill_between``, ``format``,
    ``legend``, and ``colorbar``.

    Parameters
    ----------
    xlims : sequence of segment specs, ndarray, or None, optional
        Ordered horizontal axis intervals (left to right). Each segment may be
        an :class:`AxisSegment`, a ``(lo, hi)`` or ``(lo, hi, weight)`` tuple
        (numeric or datetime), or a dict with keys ``'lo'``/``'hi'`` and
        optional ``'weight'``. At least one of ``xlims`` or ``ylims`` must be
        supplied.
    ylims : sequence of segment specs, ndarray, or None, optional
        Vertical axis intervals (ascending or descending; automatically ordered
        top-to-bottom on the figure). Accepts the same segment formats as
        ``xlims``.
    wspace : float or str, default 0.05
        Horizontal gap between adjacent broken X panels (numeric inches or
        Plotato unit string such as ``'0.08in'``).
    hspace : float or str, default 0.05
        Vertical gap between adjacent broken Y panels.
    d : float or None, default 0.015
        Normalized size of diagonal break-slash marks drawn across split
        spines. Set to ``0`` or ``None`` to suppress diagonal slashes.
    diag_size : float or None, optional
        Explicit alias overriding ``d`` when provided.
    tilt : float or None, optional
        Diagonal break-slash angle in degrees (default uses Plotato's crisp
        45-degree slant).
    width_ratios : sequence of float or None, optional
        Explicit relative column widths matching ``len(xlims)``. Overrides
        data-span proportional ratios when supplied.
    height_ratios : sequence of float or None, optional
        Explicit relative row heights matching ``len(ylims)`` (top to bottom).
    despine : bool or None, optional
        Whether to hide top and right outer spines (``True``) or keep a full
        outer box frame (``False``). Defaults to the active Plotato theme.
    figsize : tuple of (float or str, float or str) or None, optional
        Explicit figure ``(width, height)`` in inches or unit strings.
    size_in : tuple of (float or str, float or str) or None, optional
        Alias for ``figsize`` in inches.
    refwidth : float, str, or None, optional
        Target reference width of the subplot grid (e.g. ``4.6`` inches).
    refheight : float, str, or None, optional
        Target reference height of the subplot grid.
    refaspect : float or None, optional
        Reference aspect ratio ``width / height`` for the overall grid.
    journal : str or None, optional
        Optional journal column preset (e.g. ``'nature'``, ``'science'``,
        ``'ieee'``) sizing the figure automatically.
    dpi : float or None, optional
        Figure raster resolution in dots per inch.
    theme : str or None, optional
        Optional Plotato theme name applied to the created figure.
    backend : BackendName, str, or None, optional
        Rendering backend override (e.g. ``'cpu'``, ``'auto'``).
    fig : Figure or None, optional
        Optional existing Plotato :class:`Figure` in which to create the broken
        axes grid.
    xlabel : str or None, optional
        Shared bottom x-axis label.
    ylabel : str or None, optional
        Shared left y-axis label.
    title : str or None, optional
        Figure title placed above the broken-axis grid.
    suptitle : str or None, optional
        Explicit super-title placed above the figure (takes precedence over
        ``title``).
    grid : bool or None, optional
        Whether to enable major gridlines across all panels.
    xscale : str, dict, or None, optional
        Axis scale applied to X panels (e.g. ``'linear'``, ``'log'``).
    yscale : str, dict, or None, optional
        Axis scale applied to Y panels (e.g. ``'linear'``, ``'log'``).
    apply_ratios : bool, default True
        When ``True``, size broken panels proportionally to each segment's
        span (or explicit segment ``weight``). Set ``False`` for equal-sized
        panels.
    **subplot_kw : Any
        Additional keyword arguments forwarded to ``plt.subplots()`` when
        constructing the underlying figure grid.

    Returns
    -------
    BrokenAxes
        Configured :class:`BrokenAxes` container managing the figure and
        sub-axes grid.

    Raises
    ------
    ValueError
        If both ``xlims`` and ``ylims`` are ``None`` or if segment bounds are
        invalid.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> from plotato.sci_proj import broken_axes
    >>> t = np.concatenate([np.linspace(0.0, 12.0, 60), np.linspace(120.0, 140.0, 60)])
    >>> conc = np.where(t < 20.0, 10.0 * np.exp(-0.22 * t), 0.35 + 0.4 * np.exp(-0.15 * (t - 120.0)))
    >>> bax = broken_axes(
    ...     xlims=[(0.0, 12.0), (120.0, 140.0)],
    ...     refwidth=4.8,
    ...     xlabel="Time ($t$, min)",
    ...     ylabel="Concentration ($C$, mM)",
    ...     title="Biphasic Drug Clearance with Gap Break",
    ... )
    >>> bax.plot(t, conc, color="#0f766e", linewidth=1.8, label="Plasma level")
    >>> bax.legend(loc="ur")
    >>> bax.save("broken_axes_clearance.svg")
    """
    x_segs, x_dt = _parse_segments(xlims, name="xlims")
    raw_y_segs, y_dt = _parse_segments(ylims, name="ylims")
    y_segs = _normalize_y_segments_top_to_bottom(raw_y_segs)
    if x_segs is None and y_segs is None:
        raise ValueError("broken_axes() requires at least one of 'xlims' or 'ylims'")

    slash_d = _resolve_slash_size(d, diag_size)
    if tilt is not None:
        if isinstance(tilt, bool) or not math.isfinite(float(tilt)):
            raise ValueError(f"tilt must be a finite float in degrees, got {tilt!r}")
        tilt = float(tilt)

    nrows = len(y_segs) if y_segs is not None else 1
    ncols = len(x_segs) if x_segs is not None else 1
    x_tuples = [s.to_rust_tuple() for s in x_segs] if x_segs is not None else None
    y_tuples = [s.to_rust_tuple() for s in y_segs] if y_segs is not None else None

    eff_x_ratios = (
        _normalize_ratios(width_ratios, ncols, name="width_ratios")
        if width_ratios is not None
        else (
            list(compute_segment_ratios_py(x_tuples))
            if (apply_ratios and x_tuples is not None)
            else None
        )
    )
    eff_y_ratios = (
        _normalize_ratios(height_ratios, nrows, name="height_ratios")
        if height_ratios is not None
        else (
            list(compute_segment_ratios_py(y_tuples))
            if (apply_ratios and y_tuples is not None)
            else None
        )
    )

    both = x_segs is not None and y_segs is not None
    sp_kwargs = {
        k: v
        for k, v in {
            "squeeze": False,
            "wspace": wspace,
            "hspace": hspace,
            "width_ratios": eff_x_ratios,
            "height_ratios": eff_y_ratios,
            "sharex": subplot_kw.pop("sharex", "col" if both else True),
            "sharey": subplot_kw.pop("sharey", "row" if both else True),
            "spanx": subplot_kw.pop("spanx", True),
            "spany": subplot_kw.pop("spany", True),
            "figsize": figsize,
            "size_in": size_in,
            "refwidth": refwidth,
            "refheight": refheight,
            "refaspect": refaspect,
            "journal": journal,
            "dpi": dpi,
            "theme": theme,
            "backend": backend,
            **subplot_kw,
        }.items()
        if v is not None
    }

    if fig is not None:
        axs, target_fig = fig.subplots(nrows, ncols, **sp_kwargs), fig
    else:
        target_fig, axs = subplots(nrows, ncols, **sp_kwargs)

    rust_apply_ratios = apply_ratios and width_ratios is None and height_ratios is None
    owned_slashes = _configure_broken_grid_with_options(
        target_fig._handle,
        axs,
        x_tuples,
        y_tuples,
        slash_d=slash_d,
        tilt=tilt,
        despine=despine,
        apply_ratios=rust_apply_ratios,
    )
    _sync_python_axes_limits(axs, x_segs, y_segs, x_dt=x_dt, y_dt=y_dt)

    bax = BrokenAxes(
        target_fig,
        axs,
        xlims=x_segs,
        ylims=y_segs,
        diagonal_slash_size=slash_d,
        tilt=tilt,
        owned_slashes=owned_slashes,
        x_ratios=eff_x_ratios,
        y_ratios=eff_y_ratios,
    )
    init_fmt = {
        k: v
        for k, v in (
            ("xlabel", xlabel),
            ("ylabel", ylabel),
            ("title", title),
            ("suptitle", suptitle),
            ("grid", grid),
            ("xscale", xscale),
            ("yscale", yscale),
        )
        if v is not None
    }
    if init_fmt:
        bax.format(**init_fmt)
    return bax


def _validate_embedded_host(host_ax: Axes) -> str:
    """Validate that ``host_ax`` is an empty, unconverted Cartesian 2D host.

    Returns the serialized ``FigureSpec`` JSON snapshot for transactional rollback.
    """
    spec_json = host_ax._handle.to_json()
    spec_doc = json.loads(spec_json)
    ax_doc = _find_ax_spec_by_id(spec_doc, host_ax._id)

    # 1. Projection check FIRST (only Cartesian 2D hosts are supported).
    proj_spec = ax_doc.get("projection") if isinstance(ax_doc, dict) else None
    if getattr(host_ax, "_is_ternary", False):
        raise ValueError(
            "ax.broken_axis() only supports Cartesian 2D axes, got projection 'ternary'."
        )
    if getattr(host_ax, "_is_3d", False):
        raise ValueError(
            "ax.broken_axis() only supports Cartesian 2D axes, got projection '3d'."
        )
    if getattr(host_ax, "_wcs_frame", None) is not None:
        raise ValueError(
            "ax.broken_axis() only supports Cartesian 2D axes, got projection 'wcs'."
        )
    if proj_spec is not None:
        if isinstance(proj_spec, str):
            if proj_spec.strip().lower() not in _CARTESIAN_PROJECTIONS:
                raise ValueError(
                    f"ax.broken_axis() only supports Cartesian 2D axes, got projection {proj_spec!r}."
                )
        else:
            proj_name = (
                next(iter(proj_spec.keys()))
                if isinstance(proj_spec, Mapping) and proj_spec
                else repr(proj_spec)
            )
            raise ValueError(
                f"ax.broken_axis() only supports Cartesian 2D axes, got projection {proj_name!r}."
            )
    ax_proj = getattr(host_ax, "projection", None)
    if (
        isinstance(ax_proj, str)
        and ax_proj.strip()
        and ax_proj.strip().lower() not in _CARTESIAN_PROJECTIONS
    ):
        raise ValueError(
            f"ax.broken_axis() only supports Cartesian 2D axes, got projection {ax_proj!r}."
        )

    # 2. Already-converted check.
    if getattr(host_ax, "_broken_axis_converted", False) or getattr(
        host_ax, "_nested_container_hidden", False
    ):
        raise ValueError(
            "This axes has already been converted into a broken axis (or hidden container)."
        )

    if ax_doc is None:
        raise ValueError(
            f"Host axes id={host_ax._id} was not found in the parent figure specification."
        )

    # 3. Occupied checks (series, insets, patches, annotations, twins, panels, guides).
    if host_ax._current_series_count() > 0 or bool(ax_doc.get("series")):
        raise ValueError(
            "Cannot convert an axes that already contains plotted series into a broken axis; "
            "call ax.broken_axis() on an empty axes before plotting."
        )
    if (
        bool(ax_doc.get("insets"))
        or bool(getattr(host_ax, "_insets", None))
        or bool(getattr(host_ax, "_data_insets", None))
    ):
        raise ValueError(
            "Cannot convert an axes that already has insets attached into a broken axis."
        )
    if bool(ax_doc.get("patches")) or bool(getattr(host_ax, "patches", None)):
        raise ValueError(
            "Cannot convert an axes that already contains patches into a broken axis."
        )
    if bool(ax_doc.get("annotations")) or bool(getattr(host_ax, "texts", None)):
        raise ValueError(
            "Cannot convert an axes that already contains annotations or text into a broken axis."
        )
    if ax_doc.get("external_image") is not None:
        raise ValueError(
            "Cannot convert an axes with an external image overlay into a broken axis."
        )
    if (
        ax_doc.get("twin_x") is not None
        or ax_doc.get("twin_y") is not None
        or bool(ax_doc.get("extra_twins"))
        or bool(getattr(host_ax, "_is_twin_x", False))
        or bool(getattr(host_ax, "_is_twin_y", False))
    ):
        raise ValueError(
            "Cannot convert an axes with twin axes attached into a broken axis."
        )
    if bool(ax_doc.get("panels")) or any(
        bool(v) for v in (getattr(host_ax, "_panel_dict", None) or {}).values()
    ):
        raise ValueError(
            "Cannot convert an axes with marginal panels attached into a broken axis."
        )

    for guide in spec_doc.get("guides") or ():
        if isinstance(guide, Mapping):
            for payload in guide.values():
                if isinstance(payload, Mapping) and payload.get("target") == {
                    "Axes": host_ax._id
                }:
                    raise ValueError(
                        "Cannot convert an axes that already has a legend or colorbar attached into a broken axis."
                    )
    fig = getattr(host_ax, "_figure", None)
    if bool(getattr(host_ax, "_external", False)) or (
        fig is not None and host_ax._id in (getattr(fig, "_external_slots", None) or {})
    ):
        raise ValueError(
            "Cannot convert an axes with external Matplotlib/Seaborn content or external mode into a broken axis."
        )
    if fig is not None:
        for qkey in getattr(fig, "_guide_queue", ()):
            if (
                isinstance(qkey, tuple)
                and len(qkey) >= 2
                and isinstance(qkey[1], tuple)
                and len(qkey[1]) >= 2
                and qkey[1][0] == "axes"
                and qkey[1][1] == host_ax._id
            ):
                raise ValueError(
                    "Cannot convert an axes that already has a queued legend or colorbar attached into a broken axis."
                )
        for pkey in getattr(fig, "_pending_1d_colorbars", ()):
            if (
                isinstance(pkey, tuple)
                and len(pkey) >= 1
                and isinstance(pkey[0], tuple)
                and len(pkey[0]) >= 2
                and pkey[0][0] == "axes"
                and pkey[0][1] == host_ax._id
            ):
                raise ValueError(
                    "Cannot convert an axes that already has a pending colorbar attached into a broken axis."
                )

    return spec_json


def _prevalidate_embedded_init_fmt(
    init_fmt: Mapping[str, Any],
    x_segs: Sequence[AxisSegment] | None,
    y_segs: Sequence[AxisSegment] | None,
) -> None:
    forbidden = sorted(k for k in init_fmt if k in _EMBEDDED_FORBIDDEN_FIGURE_KEYS)
    if forbidden:
        keys_str = ", ".join(repr(k) for k in forbidden)
        raise ValueError(
            f"Global figure layout option(s) {keys_str} cannot be set on an embedded "
            f"BrokenAxes; call fig.format(...) on the parent figure instead, or pass "
            f"'wspace'/'hspace' to ax.broken_axis()."
        )
    mapping_abc = sorted(
        ak
        for ak in init_fmt
        if ak in _HOST_ABC_KEYS and isinstance(init_fmt[ak], Mapping)
    )
    if mapping_abc:
        keys_str = ", ".join(repr(k) for k in mapping_abc)
        raise ValueError(
            f"Mapping-valued ABC option(s) {keys_str} cannot be set on an embedded "
            f"BrokenAxes; pass a scalar value to label this slot."
        )
    for axis, segs in (("x", x_segs), ("y", y_segs)):
        if segs is None:
            continue
        for lim_key in (f"{axis}lim", f"{axis}min", f"{axis}max", f"{axis}bounds"):
            if init_fmt.get(lim_key) is not None and not isinstance(
                init_fmt[lim_key], dict
            ):
                raise ValueError(
                    f"Cannot pass a single {lim_key!r} to BrokenAxes with broken {axis.upper()} segments; "
                    f"pass a per-axes dict or configure {axis}lims at creation."
                )


def broken_axes_in_axes(
    host_ax: Axes,
    xlims: Sequence[SegmentInput] | np.ndarray | None = None,
    ylims: Sequence[SegmentInput] | np.ndarray | None = None,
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
) -> BrokenAxes:
    r"""Embed a slot-local :class:`BrokenAxes` inside an empty ``host_ax``.

    Creates isolated child sub-axes strictly inside ``host_ax``'s ``[0..1, 0..1]``
    local rectangle using :meth:`Axes.inset_axes`, leaving the parent figure
    handle, sibling subplots, parent grid ``width_ratios``/``height_ratios``,
    and existing guide queues completely untouched.

    Parameters
    ----------
    host_ax : Axes
        Empty Plotato :class:`Axes` slot within a multi-panel figure into which
        the broken-axis sub-grid is embedded.
    xlims : sequence of segment specs, ndarray, or None, optional
        Ordered horizontal axis intervals (left to right), accepting
        :class:`AxisSegment` instances, ``(lo, hi[, weight])`` tuples, or
        segment dicts. At least one of ``xlims`` or ``ylims`` must be given.
    ylims : sequence of segment specs, ndarray, or None, optional
        Vertical axis intervals (ordered top-to-bottom automatically).
    wspace : float or str, default 0.05
        Fractional horizontal gap between broken X sub-panels inside ``host_ax``.
    hspace : float or str, default 0.05
        Fractional vertical gap between broken Y sub-panels inside ``host_ax``.
    d : float or None, default 0.015
        Normalized diagonal break-slash size across split spines (``0`` or
        ``None`` disables slashes).
    diag_size : float or None, optional
        Explicit alias overriding ``d`` when provided.
    tilt : float or None, optional
        Diagonal break-slash angle in degrees.
    width_ratios : sequence of float or None, optional
        Explicit relative column widths matching ``len(xlims)``.
    height_ratios : sequence of float or None, optional
        Explicit relative row heights matching ``len(ylims)``.
    despine : bool or None, optional
        Whether to hide outer top and right spines inside the host slot.
    xlabel : str or None, optional
        Shared bottom x-axis label centered across the embedded sub-panels.
    ylabel : str or None, optional
        Shared left y-axis label centered across the embedded sub-panels.
    title : str or None, optional
        Panel title attached to ``host_ax``.
    grid : bool or None, optional
        Whether to display major gridlines across the embedded sub-panels.
    xscale : str, dict, or None, optional
        Axis scale applied to embedded X panels (e.g. ``'linear'``, ``'log'``).
    yscale : str, dict, or None, optional
        Axis scale applied to embedded Y panels (e.g. ``'linear'``, ``'log'``).
    apply_ratios : bool, default True
        Whether to size embedded sub-panels proportionally to segment spans or
        weights.
    **format_kw : Any
        Additional formatting keyword arguments forwarded to
        :meth:`BrokenAxes.format` after constructing the embedded panels.

    Returns
    -------
    BrokenAxes
        Slot-local :class:`BrokenAxes` instance with ``host_ax`` set.

    Raises
    ------
    ValueError
        If ``host_ax`` already contains data, if both ``xlims`` and ``ylims``
        are ``None``, or if segment bounds are invalid.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> from plotato.sci_proj.broken_axis import broken_axes_in_axes
    >>> fig, axs = plt.subplots(1, 2, refwidth=3.2)
    >>> x_std = np.linspace(0.0, 10.0, 60)
    >>> axs[0].plot(x_std, np.sin(x_std), color="#1d4ed8")
    >>> axs[0].format(xlabel=r"Phase ($\phi$, rad)", ylabel="Signal ($S$)", title="Continuous")
    >>> x_gap = np.concatenate([np.linspace(0.0, 4.0, 40), np.linspace(20.0, 24.0, 40)])
    >>> bax = broken_axes_in_axes(
    ...     axs[1],
    ...     xlims=[(0.0, 4.0), (20.0, 24.0)],
    ...     xlabel="Time ($t$, s)",
    ...     ylabel="Response ($R$)",
    ...     title="Embedded Broken Panel",
    ... )
    >>> bax.plot(x_gap, np.exp(-0.12 * x_gap), color="#dc2626")
    >>> fig.save("broken_axes_in_axes.svg")
    """
    spec_snapshot_json = _validate_embedded_host(host_ax)

    x_segs, x_dt = _parse_segments(xlims, name="xlims")
    raw_y_segs, y_dt = _parse_segments(ylims, name="ylims")
    y_segs = _normalize_y_segments_top_to_bottom(raw_y_segs)
    if x_segs is None and y_segs is None:
        raise ValueError("broken_axis() requires at least one of 'xlims' or 'ylims'")

    slash_d = _resolve_slash_size(d, diag_size)
    if tilt is not None:
        if isinstance(tilt, bool) or not math.isfinite(float(tilt)):
            raise ValueError(f"tilt must be a finite float in degrees, got {tilt!r}")
        tilt = float(tilt)

    nrows = len(y_segs) if y_segs is not None else 1
    ncols = len(x_segs) if x_segs is not None else 1
    x_tuples = [s.to_rust_tuple() for s in x_segs] if x_segs is not None else None
    y_tuples = [s.to_rust_tuple() for s in y_segs] if y_segs is not None else None

    gap_x = _parse_gap_fraction(wspace, name="wspace", n_segs=ncols)
    gap_y = _parse_gap_fraction(hspace, name="hspace", n_segs=nrows)

    eff_x_ratios = (
        _normalize_ratios(width_ratios, ncols, name="width_ratios")
        if width_ratios is not None
        else (
            list(compute_segment_ratios_py(x_tuples))
            if (apply_ratios and x_tuples is not None)
            else [1.0 / ncols] * ncols
        )
    )
    eff_y_ratios = (
        _normalize_ratios(height_ratios, nrows, name="height_ratios")
        if height_ratios is not None
        else (
            list(compute_segment_ratios_py(y_tuples))
            if (apply_ratios and y_tuples is not None)
            else [1.0 / nrows] * nrows
        )
    )

    rects, col_widths, row_heights = _compute_inset_rects(
        eff_x_ratios, eff_y_ratios, gap_x=gap_x, gap_y=gap_y
    )

    init_fmt: dict[str, Any] = {
        k: v
        for k, v in (
            ("xlabel", xlabel),
            ("ylabel", ylabel),
            ("title", title),
            ("grid", grid),
            ("xscale", xscale),
            ("yscale", yscale),
        )
        if v is not None
    }
    if format_kw:
        init_fmt.update(format_kw)
    _prevalidate_embedded_init_fmt(init_fmt, x_segs, y_segs)

    # Snapshot Python-side state for transactional rollback if mutation or init_fmt fails.
    fig = host_ax._figure
    orig_format_meta = dict(host_ax._format_meta)
    orig_insets = list(host_ax._insets)
    orig_data_insets = list(host_ax._data_insets)
    orig_nested_hidden = getattr(host_ax, "_nested_container_hidden", _MISSING)
    orig_converted = getattr(host_ax, "_broken_axis_converted", _MISSING)
    orig_spines_vis = {k: v._visible for k, v in (host_ax._spines_proxy or {}).items()}
    orig_guide_queue = (
        {k: dict(v) for k, v in fig._guide_queue.items()}
        if hasattr(fig, "_guide_queue")
        else None
    )
    orig_pending_cb = (
        {k: dict(v) for k, v in fig._pending_1d_colorbars.items()}
        if hasattr(fig, "_pending_1d_colorbars")
        else None
    )

    try:
        # Hide host container frame without disturbing parent figure grid or siblings.
        host_ax.format(spines="none", xticks=[], yticks=[], grid=False)
        host_ax._nested_container_hidden = True

        children: list[Axes] = []
        for r in range(nrows):
            for c in range(ncols):
                children.append(host_ax.inset_axes(rects[r][c], indicate_zoom=False))

        axs = AxesGrid(children, nrows, ncols, figure=fig)

        # Configure child sub-axes locally with apply_ratios=False so parent figure grid
        # width_ratios / height_ratios are never mutated.
        owned_slashes = _configure_broken_grid_with_options(
            host_ax._handle,
            axs,
            x_tuples,
            y_tuples,
            slash_d=slash_d,
            tilt=tilt,
            despine=despine,
            apply_ratios=False,
        )
        _sync_python_axes_limits(axs, x_segs, y_segs, x_dt=x_dt, y_dt=y_dt)

        bax = BrokenAxes(
            fig,
            axs,
            xlims=x_segs,
            ylims=y_segs,
            diagonal_slash_size=slash_d,
            tilt=tilt,
            owned_slashes=owned_slashes,
            host_ax=host_ax,
            x_ratios=eff_x_ratios,
            y_ratios=eff_y_ratios,
            col_widths=col_widths,
            row_heights=row_heights,
        )

        if init_fmt:
            bax.format(**init_fmt)

        host_ax._broken_axis_converted = True
        return bax
    except Exception:
        fig._handle.restore_from_json(spec_snapshot_json)
        host_ax._format_meta.clear()
        host_ax._format_meta.update(orig_format_meta)
        host_ax._insets[:] = orig_insets
        host_ax._data_insets[:] = orig_data_insets
        if orig_nested_hidden is _MISSING:
            if hasattr(host_ax, "_nested_container_hidden"):
                delattr(host_ax, "_nested_container_hidden")
        else:
            host_ax._nested_container_hidden = orig_nested_hidden
        if orig_converted is _MISSING:
            if hasattr(host_ax, "_broken_axis_converted"):
                delattr(host_ax, "_broken_axis_converted")
        else:
            host_ax._broken_axis_converted = orig_converted
        if host_ax._spines_proxy:
            for side, vis in orig_spines_vis.items():
                if side in host_ax._spines_proxy:
                    host_ax._spines_proxy[side]._visible = vis
        if orig_guide_queue is not None and hasattr(fig, "_guide_queue"):
            fig._guide_queue.clear()
            fig._guide_queue.update(orig_guide_queue)
        if orig_pending_cb is not None and hasattr(fig, "_pending_1d_colorbars"):
            fig._pending_1d_colorbars.clear()
            fig._pending_1d_colorbars.update(orig_pending_cb)
        raise


__all__ = [
    "AxisSegment",
    "BrokenAxes",
    "broken_axes",
    "broken_axes_in_axes",
]
