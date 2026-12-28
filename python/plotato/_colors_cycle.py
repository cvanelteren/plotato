"""Property ``Cycle`` constructor, cycle spec resolution, and ``get_colors``."""

from __future__ import annotations

import logging

import math
from collections.abc import Iterable, Iterator, Mapping, Sequence
from typing import Any
from ._typing import CycleLike

import numpy as np

from ._colors_cmap import Colormap
from ._colors_cmap_helpers import (
    _interpolate_stops,
    _is_scalar_num,
    _lookup_builtin_stops,
    _lookup_custom_cmap,
    _lookup_custom_cycle,
    _resolve_cycle_colors,
    _split_cmap_suffix,
)
from ._colors_convert import (
    parse_color_rgba,
    rgba_to_hex,
    to_hex,
)

_LOGGER = logging.getLogger("plotato")

_CYCLE_PROP_ALIASES: dict[str, str] = {
    "c": "color",
    "color": "color",
    "colors": "color",
    "ls": "linestyle",
    "linestyle": "linestyle",
    "linestyles": "linestyle",
    "lw": "linewidth",
    "linewidth": "linewidth",
    "linewidths": "linewidth",
    "m": "marker",
    "marker": "marker",
    "markers": "marker",
    "ms": "markersize",
    "markersize": "markersize",
    "markersizes": "markersize",
    "a": "alpha",
    "alpha": "alpha",
    "alphas": "alpha",
    "d": "dashes",
    "dashes": "dashes",
    "mew": "markeredgewidth",
    "markeredgewidth": "markeredgewidth",
    "markeredgewidths": "markeredgewidth",
    "mec": "markeredgecolor",
    "markeredgecolor": "markeredgecolor",
    "markeredgecolors": "markeredgecolor",
    "mfc": "markerfacecolor",
    "markerfacecolor": "markerfacecolor",
    "markerfacecolors": "markerfacecolor",
}


def _normalize_cycle_prop_list(prop_name: str, val: object) -> list[Any]:
    if prop_name == "dashes":
        if (
            isinstance(val, (tuple, list))
            and len(val) > 0
            and all(isinstance(v, (int, float, np.number)) for v in val)
        ):
            return [tuple(float(v) for v in val)]
        if isinstance(val, (tuple, list)):
            return list(val)
        return [val]
    if isinstance(val, (str, bytes)) or not isinstance(val, Sequence):
        return [val]
    return list(val)


class Cycle:
    """UltraPlot-style multi-property cycle helper supporting colors, linestyles, markers, and linewidths.

    Aligns all cycled artist properties to their least-common-multiple length so
    sequential plotting calls step cleanly through color, linestyle, marker, and
    width combinations.

    Parameters
    ----------
    *args : str, Cycle, Colormap, Cycler, or Sequence
        One or more palette/cycle/colormap names, ``Cycle``/``Colormap``
        instances, Matplotlib ``Cycler`` objects, or explicit color lists. An
        optional trailing integer sets ``samples``.
    samples : int or Sequence[float], optional
        Number of colors to sample (or normalized sample positions in ``[0, 1]``).
    N : int or Sequence[float], optional
        Alias for ``samples``.
    name : str, optional
        Explicit name assigned to the cycle.
    left : float or Sequence[float], default: 0.0
        Lower fractional slice bound when sampling from a colormap or cycle.
    right : float or Sequence[float], default: 1.0
        Upper fractional slice bound when sampling from a colormap or cycle.
    reverse : bool or Sequence[bool], default: False
        If ``True``, reverse color ordering.
    shift : float or Sequence[float], default: 0.0
        Cyclic phase rotation in degrees when sampling from a colormap.
    cut : float or Sequence[float | None], optional
        Central fraction excised when sampling from a diverging colormap.
    **kwargs : Any
        Additional cycled artist properties (for example ``ls``/``linestyle``,
        ``lw``/``linewidth``, ``m``/``marker``, ``ms``/``markersize``,
        ``alpha``, ``dashes``, ``mec``, ``mfc``).

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> t = np.linspace(0.0, 5.0, 140)
    >>> cyc = plt.Cycle("viridis", samples=4, left=0.1, right=0.85, linestyle=["-", "--", "-.", ":"])
    >>> fig, ax = plt.subplots(refwidth=3.8)
    >>> for idx, rate in enumerate((0.25, 0.5, 0.85, 1.3)):
    ...     p = cyc.props_at(idx)
    ...     ax.plot(t, np.exp(-rate * t), color=p["color"], linestyle=p["linestyle"], label=f"k = {rate}")
    >>> ax.legend(title="Decay rate")
    >>> ax.format(xlabel="Time ($t$, s)", ylabel="Fraction ($f$)", title="Multi-Property Cycle")
    >>> svg = fig.to_svg()
    """

    def __init__(
        self,
        *args: Any,
        samples: int | Sequence[float] | None = None,
        N: int | Sequence[float] | None = None,
        name: str | None = None,
        left: float | Sequence[float] = 0.0,
        right: float | Sequence[float] = 1.0,
        reverse: bool | Sequence[bool] = False,
        shift: float | Sequence[float] = 0.0,
        cut: float | Sequence[float | None] | None = None,
        **kwargs: Any,
    ) -> None:
        if samples is None and N is not None:
            samples = N
        raw_args = list(args)
        if (
            raw_args
            and samples is None
            and len(raw_args) >= 2
            and _is_scalar_num(raw_args[-1])
        ):
            samples = int(raw_args.pop())

        if isinstance(samples, (int, np.integer)) and int(samples) < 1:
            raise ValueError(f"samples must be >= 1, got {samples!r}")

        extra_props = {}
        kw_colors: list[str] | None = None
        for k, v in kwargs.items():
            canon = _CYCLE_PROP_ALIASES.get(k.lower(), k)
            vals = _normalize_cycle_prop_list(canon, v)
            if len(vals) == 0:
                raise ValueError(f"Cycle property {k!r} must not be empty")
            if canon == "color":
                kw_colors = [
                    rgba_to_hex(parse_color_rgba(c), include_alpha=True) for c in vals
                ]
            else:
                extra_props[canon] = vals

        base_colors: list[str] = []
        merged_props = {}
        derived_name: str | None = None
        sampled_directly = False

        n_args = len(raw_args)

        def _expand_cycle_opt(opt: object, default: object) -> list[Any]:
            if n_args == 0:
                return []
            if isinstance(opt, Sequence) and not isinstance(opt, (str, bytes)):
                if len(opt) == n_args:
                    return list(opt)
                raise ValueError(f"Got {n_args} cycle arguments but {len(opt)} values")
            return [default if opt is None else opt] * n_args

        if (
            n_args > 1
            and isinstance(samples, Sequence)
            and not isinstance(samples, (str, bytes))
        ):
            if len(samples) != n_args:
                raise ValueError(
                    f"Got {n_args} cycle arguments but {len(samples)} samples"
                )
            per_samples: list[int | None] = [
                int(s) if s is not None else None for s in samples
            ]
            global_samples: int | Sequence[float] | None = None
        else:
            per_samples = [None] * n_args
            global_samples = samples

        lefts = _expand_cycle_opt(left, 0.0)
        rights = _expand_cycle_opt(right, 1.0)
        revs = _expand_cycle_opt(reverse, False)
        shifts = _expand_cycle_opt(shift, 0.0)
        cuts = _expand_cycle_opt(cut, None)

        if not raw_args:
            if kw_colors is not None:
                base_colors = list(kw_colors)
                derived_name = "custom"
            else:
                base_colors = ["#000000"]
                derived_name = "black"
        else:
            for item, l_i, r_i, rv_i, sh_i, ct_i, samp_i in zip(
                raw_args, lefts, rights, revs, shifts, cuts, per_samples
            ):
                l_val = float(l_i)
                r_val = float(r_i)
                rv_val = bool(rv_i)
                sh_val = float(sh_i)
                ct_val = float(ct_i) if ct_i is not None else None

                if isinstance(item, Cycle):
                    derived_name = derived_name or item.name
                    item_colors = list(item.colors)
                    if rv_val:
                        item_colors = list(reversed(item_colors))
                    if samp_i is not None:
                        sn = int(samp_i)
                        if sn <= len(item_colors):
                            item_colors = item_colors[:sn]
                        else:
                            stops = [parse_color_rgba(c) for c in item_colors]
                            item_colors = [
                                rgba_to_hex(
                                    _interpolate_stops(stops, i / float(max(1, sn - 1)))
                                )
                                for i in range(sn)
                            ]
                        sampled_directly = True
                    base_colors.extend(item_colors)
                    for pk, pv in item._props.items():
                        if pk != "color":
                            merged_props.setdefault(pk, []).extend(pv)
                elif hasattr(item, "by_key") and callable(item.by_key):
                    derived_name = derived_name or "custom"
                    cyc_colors = _extract_cycler_colors(item)
                    if cyc_colors:
                        item_colors = list(cyc_colors)
                        if rv_val:
                            item_colors = list(reversed(item_colors))
                        base_colors.extend(item_colors)
                    try:
                        bk = item.by_key()
                        if isinstance(bk, Mapping):
                            for pk, pv in bk.items():
                                if pk != "color" and isinstance(pv, Sequence):
                                    merged_props.setdefault(pk, []).extend(list(pv))
                    except (AttributeError, KeyError, TypeError, ValueError) as _exc:
                        _LOGGER.debug(
                            "_colors_cycle.__init__: suppressed %s: %s",
                            type(_exc).__name__,
                            _exc,
                        )
                elif isinstance(item, Colormap):
                    cm = Colormap(
                        item,
                        left=l_val,
                        right=r_val,
                        reverse=rv_val,
                        shift=sh_val,
                        cut=ct_val,
                    )
                    derived_name = derived_name or cm.name
                    if samp_i is not None:
                        item_colors = cm.colors(int(samp_i))
                        sampled_directly = True
                    elif isinstance(global_samples, Sequence) and not isinstance(
                        global_samples, (str, bytes)
                    ):
                        item_colors = [cm.sample(float(t)) for t in global_samples]
                        sampled_directly = True
                    elif len(raw_args) == 1:
                        n = (
                            int(global_samples)
                            if global_samples is not None
                            else (cm.discrete or 6)
                        )
                        item_colors = cm.colors(n)
                        sampled_directly = True
                    else:
                        n = 16 if global_samples is not None else (cm.discrete or 6)
                        item_colors = cm.colors(n)
                    base_colors.extend(item_colors)
                elif isinstance(item, str):
                    raw_name = item.strip()
                    custom_cyc = _lookup_custom_cycle(raw_name)
                    if custom_cyc is not None:
                        derived_name = derived_name or custom_cyc.name
                        item_colors = list(custom_cyc.colors)
                        if rv_val:
                            item_colors = list(reversed(item_colors))
                        if samp_i is not None:
                            sn = int(samp_i)
                            item_colors = (
                                item_colors[:sn]
                                if sn <= len(item_colors)
                                else [
                                    rgba_to_hex(
                                        _interpolate_stops(
                                            [parse_color_rgba(c) for c in item_colors],
                                            i / float(max(1, sn - 1)),
                                        )
                                    )
                                    for i in range(sn)
                                ]
                            )
                            sampled_directly = True
                        base_colors.extend(item_colors)
                        for pk, pv in custom_cyc._props.items():
                            if pk != "color":
                                merged_props.setdefault(pk, []).extend(pv)
                    elif (resolved_cyc := _resolve_cycle_colors(raw_name)) is not None:
                        canon, hexes = resolved_cyc
                        derived_name = derived_name or canon
                        item_colors = list(hexes)
                        if l_val != 0.0 or r_val != 1.0:
                            lo = int(math.floor(l_val * len(item_colors)))
                            hi = max(lo + 1, int(math.ceil(r_val * len(item_colors))))
                            item_colors = item_colors[lo:hi]
                        if rv_val:
                            item_colors = list(reversed(item_colors))
                        if samp_i is not None:
                            sn = int(samp_i)
                            item_colors = (
                                item_colors[:sn]
                                if sn <= len(item_colors)
                                else [
                                    rgba_to_hex(
                                        _interpolate_stops(
                                            [parse_color_rgba(c) for c in item_colors],
                                            i / float(max(1, sn - 1)),
                                        )
                                    )
                                    for i in range(sn)
                                ]
                            )
                            sampled_directly = True
                        base_colors.extend(item_colors)
                    else:
                        cm = Colormap(
                            item,
                            left=l_val,
                            right=r_val,
                            reverse=rv_val,
                            shift=sh_val,
                            cut=ct_val,
                        )
                        derived_name = derived_name or cm.name
                        if samp_i is not None:
                            item_colors = cm.colors(int(samp_i))
                            sampled_directly = True
                        elif isinstance(global_samples, Sequence) and not isinstance(
                            global_samples, (str, bytes)
                        ):
                            item_colors = [cm.sample(float(t)) for t in global_samples]
                            sampled_directly = True
                        elif len(raw_args) == 1:
                            n = (
                                int(global_samples)
                                if global_samples is not None
                                else (cm.discrete or 6)
                            )
                            item_colors = cm.colors(n)
                            sampled_directly = True
                        else:
                            n = 16 if global_samples is not None else (cm.discrete or 6)
                            item_colors = cm.colors(n)
                        base_colors.extend(item_colors)
                elif isinstance(item, Sequence):
                    if len(item) == 0:
                        raise ValueError("Cycle colors sequence must not be empty")
                    derived_name = derived_name or "custom"
                    item_colors = [rgba_to_hex(parse_color_rgba(c)) for c in item]
                    if rv_val:
                        item_colors = list(reversed(item_colors))
                    if samp_i is not None:
                        sn = int(samp_i)
                        item_colors = (
                            item_colors[:sn]
                            if sn <= len(item_colors)
                            else [
                                rgba_to_hex(
                                    _interpolate_stops(
                                        [parse_color_rgba(c) for c in item_colors],
                                        i / float(max(1, sn - 1)),
                                    )
                                )
                                for i in range(sn)
                            ]
                        )
                        sampled_directly = True
                    base_colors.extend(item_colors)
                else:
                    raise TypeError(
                        f"Cycle expects a name, Colormap, Cycle, or sequence of colors, got {type(item).__name__}"
                    )

            if kw_colors is not None:
                base_colors.extend(kw_colors)

        for pk, pv in extra_props.items():
            merged_props[pk] = pv

        if (
            global_samples is not None
            and not sampled_directly
            and not isinstance(global_samples, Sequence)
        ):
            n = int(global_samples)
            if len(raw_args) <= 1:
                if n <= len(base_colors):
                    base_colors = base_colors[:n]
                else:
                    stops = [parse_color_rgba(c) for c in base_colors]
                    base_colors = [
                        rgba_to_hex(_interpolate_stops(stops, i / float(max(1, n - 1))))
                        for i in range(n)
                    ]
            else:
                stops = [parse_color_rgba(c) for c in base_colors]
                base_colors = (
                    [rgba_to_hex(stops[len(stops) // 2])]
                    if n == 1
                    else [
                        rgba_to_hex(_interpolate_stops(stops, i / float(n - 1)))
                        for i in range(n)
                    ]
                )

        # Align all property lists to their least common multiple length.
        all_lists = {"color": list(base_colors)}
        all_lists.update(merged_props)
        lengths = [len(v) for v in all_lists.values() if len(v) > 0]
        cycle_len = math.lcm(*lengths) if lengths else 1
        aligned = {}
        for pk, pv in all_lists.items():
            aligned[pk] = [pv[i % len(pv)] for i in range(cycle_len)]

        self.name = str(name) if name is not None else (derived_name or "custom")
        self.colors = aligned["color"]
        self._props: dict[str, list[Any]] = aligned
        self._next_idx = 0

    def by_key(self) -> dict[str, list[Any]]:
        """Return a dict mapping each cycled property name to its full aligned value list.

        Returns
        -------
        dict[str, list[Any]]
            Mapping from canonical property name (``"color"``, ``"linestyle"``,
            etc.) to its full LCM-aligned value list.
        """
        return {k: list(v) for k, v in self._props.items()}

    def props_at(self, index: int) -> dict[str, object]:
        """Return the property dictionary at ``index`` wrapping cyclically.

        Parameters
        ----------
        index : int
            Zero-based cycle position (wrapped modulo ``len(self)``).

        Returns
        -------
        dict[str, Any]
            Dictionary of property values for the requested cycle slot.
        """
        idx = int(index) % len(self.colors)
        return {k: v[idx] for k, v in self._props.items()}

    def get_next(self) -> dict[str, object]:
        """Advance the internal cycle cursor and return the next property dictionary.

        Returns
        -------
        dict[str, Any]
            Property dictionary at the current cursor slot before advancing.
        """
        props = self.props_at(self._next_idx)
        self._next_idx = (self._next_idx + 1) % len(self.colors)
        return props

    def color_at(self, index: int) -> str:
        """Return the hex color at ``index`` wrapping cyclically.

        Parameters
        ----------
        index : int
            Zero-based cycle index (wrapped modulo ``len(self)``).

        Returns
        -------
        str
            Hexadecimal color string at ``index``.
        """
        return self.colors[int(index) % len(self.colors)]

    def to_list(self) -> list[str]:
        """Return a list copy of hex colors in this cycle.

        Returns
        -------
        list[str]
            List of hexadecimal color strings.
        """
        return list(self.colors)

    def to_plotato_cycle(self) -> list[str]:
        """Return hex colors suitable for ``FigureHandle.format_axes(..., cycle=...)``.

        Returns
        -------
        list[str]
            List of hexadecimal color strings for the native Rust engine.
        """
        return list(self.colors)

    def __len__(self) -> int:
        return len(self.colors)

    def __iter__(self) -> Iterator[str]:
        return iter(self.colors)

    def __getitem__(self, index: int | slice) -> str | list[str]:
        if isinstance(index, slice):
            return self.colors[index]
        return self.color_at(index)

    def __repr__(self) -> str:
        if len(self._props) <= 1:
            return f"Cycle({self.name!r}, colors={self.colors!r})"
        return f"Cycle({self.name!r}, props={self._props!r})"


def _extract_cycler_colors(cycle: CycleLike) -> list[str] | None:
    """Extract normalized hex color strings from a Matplotlib ``cycler.Cycler`` object."""
    by_key = getattr(cycle, "by_key", None)
    if not callable(by_key):
        return None
    try:
        bk = by_key()
        if isinstance(bk, Mapping):
            raw_cols = bk.get("color") or bk.get("c")
            if raw_cols is not None:
                return [to_hex(c) for c in raw_cols]
    except (AttributeError, KeyError, TypeError, ValueError) as _exc:
        _LOGGER.debug(
            "_colors_cycle._extract_cycler_colors: suppressed %s: %s",
            type(_exc).__name__,
            _exc,
        )
    try:
        cols: list[str] = []
        if isinstance(cycle, Iterable):
            for entry in cycle:
                if isinstance(entry, Mapping):
                    c = entry.get("color", entry.get("c"))
                    if c is not None:
                        cols.append(to_hex(c))
        if cols:
            return cols
    except (AttributeError, KeyError, TypeError, ValueError) as _exc:
        _LOGGER.debug(
            "_colors_cycle._extract_cycler_colors: suppressed %s: %s",
            type(_exc).__name__,
            _exc,
        )
    return None


def resolve_cycle_spec(cycle: CycleLike | None) -> Any:
    """Convert a ``Cycle``, ``Colormap``, or Matplotlib ``Cycler`` into a spec acceptable by Rust ``parse_cycle``.

    Parameters
    ----------
    cycle : Cycle, Colormap, Cycler, str, or Sequence
        Cycle object, colormap, registered cycle name, or color sequence.

    Returns
    -------
    Any
        List of hex colors or canonical cycle name ready for the Rust engine.
    """
    if isinstance(cycle, Cycle):
        return cycle.to_plotato_cycle()
    if isinstance(cycle, Colormap):
        return cycle.colors(cycle.discrete or 6)
    if cycle is None:
        return None
    cyc_cols = _extract_cycler_colors(cycle)
    if cyc_cols is not None:
        return cyc_cols
    if isinstance(cycle, str):
        custom = _lookup_custom_cycle(cycle.strip())
        if custom is not None:
            return custom.to_plotato_cycle()
    return cycle


def get_colors(
    cmap_or_cycle: str | Colormap | Cycle | Sequence[object],
    samples: int | None = None,
    left: float = 0.0,
    right: float = 1.0,
) -> list[str]:
    """Return a list of hex color strings sampled from a colormap, cycle, or color list.

    Parameters
    ----------
    cmap_or_cycle : str, Colormap, Cycle, or Sequence[object]
        Colormap name, cycle name, ``Colormap``/``Cycle`` object, or color sequence.
    samples : int, optional
        Number of colors to sample (defaults to the cycle length or ``6`` for
        continuous colormaps).
    left : float, default: 0.0
        Lower fractional truncation bound in ``[0.0, 1.0)``.
    right : float, default: 1.0
        Upper fractional truncation bound in ``(0.0, 1.0]``.

    Returns
    -------
    list[str]
        Sampled hexadecimal color strings.

    Raises
    ------
    ValueError
        If ``left`` and ``right`` do not satisfy ``0.0 <= left < right <= 1.0``.
    """
    left_f = float(left)
    right_f = float(right)
    if not (0.0 <= left_f < right_f <= 1.0):
        raise ValueError(
            f"Expected 0.0 <= left < right <= 1.0, got left={left}, right={right}"
        )

    if isinstance(cmap_or_cycle, Colormap):
        cm = Colormap(cmap_or_cycle, left=left_f, right=right_f)
        n = int(samples) if samples is not None else (cm.discrete or 6)
        return cm.colors(n)

    if isinstance(cmap_or_cycle, Cycle):
        return Cycle(cmap_or_cycle, samples=samples).to_list()

    if isinstance(cmap_or_cycle, str):
        raw = cmap_or_cycle.strip()
        key = raw.lower()
        if (
            (
                _lookup_custom_cycle(raw) is not None
                or _resolve_cycle_colors(raw) is not None
            )
            and left_f == 0.0
            and right_f == 1.0
        ):
            return Cycle(raw, samples=samples).to_list()
        if (
            _lookup_custom_cmap(raw) is not None
            or _lookup_builtin_stops(_split_cmap_suffix(raw)[0]) is not None
        ):
            cm = Colormap(raw, left=left_f, right=right_f)
            n = int(samples) if samples is not None else (cm.discrete or 6)
            return cm.colors(n)
        return Cycle(raw, samples=samples).to_list()

    return Cycle(cmap_or_cycle, samples=samples).to_list()
