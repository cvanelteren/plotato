"""Segment parsing, geometry, and low-level helpers for broken axes."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, TypeAlias

import numpy as np

from .._bridge import figure_bridge
from .._axes_helpers import _ArtistHandle, _ArtistList
from ..colors import rgba_to_hex
from ..data import coerce_coord_scalar, finite_runs, is_datetime_scalar
from ..figure import Figure
from ._common import first_not_none

if TYPE_CHECKING:
    from .broken_axis import BrokenAxes


_DEFAULT_CYCLE_HEX = ("#0072b2", "#d55e00", "#009e73", "#cc79a7", "#f0e442", "#56b4e9")

_FIGURE_FORMAT_KEYS: frozenset[str] = frozenset(
    [
        "suptitle",
        "figtitle",
        "suptitlesize",
        "suptitleweight",
        "suptitlepad",
        "suptitlecolor",
        "abc",
        "abcloc",
        "abc_loc",
        "abcborder",
        "abcbbox",
        "abcsize",
        "abcweight",
        "abccolor",
        "abcpad",
        "leftlabels",
        "rightlabels",
        "toplabels",
        "bottomlabels",
        "collabels",
        "rowlabels",
        "toplabelweight",
        "leftlabelweight",
        "rightlabelweight",
        "bottomlabelweight",
        "toplabelsize",
        "leftlabelsize",
        "rightlabelsize",
        "bottomlabelsize",
        "wspace",
        "hspace",
        "space",
        "left",
        "right",
        "top",
        "bottom",
        "outerpad",
        "innerpad",
        "panelpad",
        "includepanels",
        "align_row_titles",
        "theme",
        "dpi",
        "size_in",
        "figsize",
    ]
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
    | tuple[object, object]
    | tuple[object, object, float | None]
    | Sequence[object]
    | Mapping[str, object]
)


class _BrokenArtistList(_ArtistList):
    """``_ArtistList`` whose ``.format(...)`` chains to the parent :class:`BrokenAxes`."""

    def __init__(self, bax: Any, items: Sequence[_ArtistHandle] = ()) -> None:
        super().__init__(bax.axs[0], items)
        self._bax = bax

    def format(self, **kwargs: object) -> BrokenAxes:  # type: ignore[override]
        return self._bax.format(**kwargs)


def _pop_alias(kw: dict[str, object], *keys: str, default: object = None) -> Any:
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
            raise ValueError(  # noqa: TRY004
                f"Invalid segment at {name}[{idx}]: expected (lo, hi), (lo, hi, weight), or dict"
            )
        lo, dt_lo = _coerce_segment_endpoint(lo_r, name=f"{name}[{idx}][0]")
        hi, dt_hi = _coerce_segment_endpoint(hi_r, name=f"{name}[{idx}][1]")
        has_dt = has_dt or dt_lo or dt_hi
        parsed.append(
            AxisSegment(
                lo=lo,
                hi=hi,
                weight=(
                    float(np.asarray(weight, dtype=np.float64))
                    if weight is not None
                    else None
                ),
            )
        )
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
        spec_doc = figure_bridge(fig).spec_meta()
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
            rgba = (
                float(c.get("r", 0)),
                float(c.get("g", 0)),
                float(c.get("b", 0)),
                float(c.get("a", 1)),
            )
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


def _hue_group_masks(hue_arr: np.ndarray) -> list[tuple[object, np.ndarray]]:
    n = int(hue_arr.size)
    nan_key = object()
    buckets: dict[object, tuple[object, list[int]]] = {}
    for idx, val in enumerate(hue_arr.tolist()):
        key = (
            nan_key
            if isinstance(val, (float, np.floating)) and math.isnan(float(val))
            else val
        )
        buckets.setdefault(key, (val, []))[1].append(idx)
    out: list[tuple[object, np.ndarray]] = []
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
