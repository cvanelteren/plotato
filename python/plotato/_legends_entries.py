"""LegendEntry container and entry color/style normalization helpers."""

from __future__ import annotations

import json
import logging
import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, cast

from ._typing import ColorLike, ColorSequence

import numpy as np

from ._legends_registry import (
    _ENTRY_STYLE_KEYS,
    _MARKER_ALIASES,
    _TARGET_SPAN_KEYS,
    _VALID_KINDS,
)
from .colors import _NAMED_COLORS, Colormap, Cycle, parse_color_rgba, rgba_to_hex
from .rc import rc

_LOGGER = logging.getLogger("plotato")


@dataclass
class LegendEntry:
    """Declarative specification for a single semantic legend swatch and label.

    Parameters
    ----------
    label : str
        Text label displayed next to the swatch in the legend.
    color : str or tuple[float, ...], default: "#1f77b4"
        Primary swatch color (hex string, named color, or RGB/RGBA tuple).
    kind : {"line", "marker", "patch", "fill"}, default: "line"
        Visual handle primitive rendered for this entry.
    linestyle : str, optional
        Line dash style (for example ``"-"``, ``"--"``, ``":"``, ``"-."``).
    linewidth : float, optional
        Stroke width in points for line or patch outlines.
    marker : str, optional
        Marker glyph specification (for example ``"o"``, ``"s"``, ``"^"``).
    markersize : float, optional
        Marker diameter in points.
    alpha : float, default: 1.0
        Opacity in ``[0.0, 1.0]`` applied to the swatch color.
    edgecolor : str or tuple[float, ...], optional
        Outline color for marker or patch swatches.
    hatch : str, optional
        Hatching pattern string (for example ``"//"``, ``"xx"``) for patch entries.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> x = np.linspace(0.0, 6.0, 120)
    >>> fig, ax = plt.subplots(refwidth=3.6)
    >>> ax.plot(x, np.exp(-0.4 * x), color="#1f77b4")
    >>> ax.plot(x, np.exp(-0.9 * x), color="#d62728", linestyle="--")
    >>> entries = [
    ...     plt.LegendEntry.line("Slow decay", color="#1f77b4", linestyle="-"),
    ...     plt.LegendEntry.line("Fast decay", color="#d62728", linestyle="--"),
    ... ]
    >>> plt.entrylegend(ax, entries, title="Regime")
    >>> svg = fig.to_svg()
    """

    label: str
    color: str = "#1f77b4"
    kind: str = "line"
    linestyle: str | None = None
    linewidth: float | None = None
    marker: str | None = None
    markersize: float | None = None
    alpha: float = 1.0
    edgecolor: str | None = None
    hatch: str | None = None

    def __post_init__(self) -> None:
        self.label = str(self.label)
        norm_kind = str(self.kind).strip().lower()
        if norm_kind not in _VALID_KINDS:
            raise ValueError(
                f"LegendEntry kind must be one of {sorted(_VALID_KINDS)}, got {self.kind!r}"
            )
        self.kind = norm_kind

        alpha_val = float(self.alpha)
        if not math.isfinite(alpha_val) or not (0.0 <= alpha_val <= 1.0):
            raise ValueError(
                f"LegendEntry alpha must be in [0.0, 1.0], got {self.alpha!r}"
            )
        self.alpha = alpha_val

        if not isinstance(self.color, str):
            self.color = rgba_to_hex(parse_color_rgba(self.color), include_alpha=True)
        if self.edgecolor is not None and not isinstance(self.edgecolor, str):
            self.edgecolor = rgba_to_hex(
                parse_color_rgba(self.edgecolor), include_alpha=True
            )
        if self.marker is not None:
            self.marker = _MARKER_ALIASES.get(self.marker, self.marker)
        if self.linewidth is not None:
            self.linewidth = float(self.linewidth)
        if self.markersize is not None:
            self.markersize = float(self.markersize)

    @classmethod
    def line(
        cls,
        label: str,
        color: str = "#1f77b4",
        *,
        linestyle: str | None = None,
        ls: str | None = None,
        linewidth: float | None = None,
        lw: float | None = None,
        marker: str | None = None,
        markersize: float | None = None,
        ms: float | None = None,
        alpha: float = 1.0,
    ) -> LegendEntry:
        """Construct a line-kind ``LegendEntry``.

        Parameters
        ----------
        label : str
            Legend label string.
        color : str, default: "#1f77b4"
            Line color string (hex or named color).
        linestyle : str, optional
            Line style (``"-"``, ``"--"``, ``":"``, ``"-."``).
        ls : str, optional
            Shorthand alias for ``linestyle``.
        linewidth : float, optional
            Line width in points.
        lw : float, optional
            Shorthand alias for ``linewidth``.
        marker : str, optional
            Optional marker drawn at the midpoint of the line swatch.
        markersize : float, optional
            Optional marker size in points.
        ms : float, optional
            Shorthand alias for ``markersize``.
        alpha : float, default: 1.0
            Swatch opacity in ``[0.0, 1.0]``.

        Returns
        -------
        LegendEntry
            Configured line-kind legend entry.
        """
        return cls(
            label=label,
            color=color,
            kind="line",
            linestyle=linestyle if linestyle is not None else ls,
            linewidth=linewidth if linewidth is not None else lw,
            marker=marker,
            markersize=markersize if markersize is not None else ms,
            alpha=alpha,
        )

    @classmethod
    def from_marker(
        cls,
        label: str,
        color: str = "#1f77b4",
        *,
        marker: str = "o",
        markersize: float | None = None,
        ms: float | None = None,
        edgecolor: str | None = None,
        mec: str | None = None,
        alpha: float = 1.0,
    ) -> LegendEntry:
        """Construct a marker-kind ``LegendEntry``.

        Parameters
        ----------
        label : str
            Legend label string.
        color : str, default: "#1f77b4"
            Marker fill color string.
        marker : str, default: "o"
            Marker symbol (for example ``"o"``, ``"s"``, ``"^"``, ``"D"``).
        markersize : float, optional
            Marker size in points.
        ms : float, optional
            Shorthand alias for ``markersize``.
        edgecolor : str, optional
            Marker outline color string.
        mec : str, optional
            Shorthand alias for ``edgecolor``.
        alpha : float, default: 1.0
            Swatch opacity in ``[0.0, 1.0]``.

        Returns
        -------
        LegendEntry
            Configured marker-kind legend entry.
        """
        return cls(
            label=label,
            color=color,
            kind="marker",
            marker=marker,
            markersize=markersize if markersize is not None else ms,
            edgecolor=edgecolor if edgecolor is not None else mec,
            alpha=alpha,
        )

    def to_dict(self) -> dict[str, object]:
        """Serialize this ``LegendEntry`` to a schema dict accepted by Rust ``parse_legend_entries``.

        Returns
        -------
        dict[str, Any]
            Dictionary with keys ``label``, ``color``, ``kind``, ``linestyle``,
            ``linewidth``, ``marker``, ``markersize``, ``alpha``, ``edgecolor``,
            and ``hatch``.
        """
        return {
            "label": self.label,
            "color": _resolve_entry_color_with_alpha(self.color, self.alpha),
            "kind": self.kind,
            "linestyle": self.linestyle,
            "linewidth": self.linewidth,
            "marker": self.marker,
            "markersize": self.markersize,
            "alpha": self.alpha,
            "edgecolor": self.edgecolor,
            "hatch": self.hatch,
        }


def _is_single_color_sequence(obj: object) -> bool:
    if isinstance(obj, (tuple, list)) and len(obj) in (3, 4):
        return all(
            isinstance(v, (int, float, np.number)) and not isinstance(v, bool)
            for v in obj
        )
    return False


def _color_to_hex(color: object) -> str:
    if isinstance(color, str):
        return color
    return rgba_to_hex(parse_color_rgba(cast(Any, color)), include_alpha=True)


def _resolve_entry_color_with_alpha(
    color: ColorLike | ColorSequence, alpha: float
) -> str:
    if alpha >= 1.0 and isinstance(color, str):
        return color
    r, g, b, a = parse_color_rgba(color)
    return rgba_to_hex((r, g, b, min(1.0, max(0.0, a * alpha))), include_alpha=True)


def _resolve_target_cycle(target: object, axes_id: int | None = None) -> Cycle:
    """Resolve the active color cycle for `target` (respecting axes/theme overrides)."""
    handle = getattr(target, "_handle", None)
    if handle is not None and (
        hasattr(handle, "spec_meta_json") or hasattr(handle, "to_json")
    ):
        try:
            raw_json = (
                handle.spec_meta_json()
                if hasattr(handle, "spec_meta_json")
                else handle.to_json()
            )
            spec = json.loads(raw_json)
            if axes_id is not None:
                for ax in spec.get("axes", ()):
                    if int(ax.get("id", -1)) == axes_id:
                        ax_cycle = (ax.get("config") or {}).get("cycle")
                        if ax_cycle and ax_cycle.get("colors"):
                            return Cycle(
                                [
                                    rgba_to_hex(
                                        (c["r"], c["g"], c["b"], c.get("a", 1.0))
                                    )
                                    for c in ax_cycle["colors"]
                                ]
                            )
                        break
            theme_cycle = ((spec.get("theme") or {}).get("cycle") or {}).get("colors")
            if theme_cycle:
                return Cycle(
                    [
                        rgba_to_hex((c["r"], c["g"], c["b"], c.get("a", 1.0)))
                        for c in theme_cycle
                    ]
                )
        except (AttributeError, KeyError, RuntimeError, TypeError, ValueError) as exc:
            _LOGGER.debug("Failed to read theme/axes cycle from spec metadata: %s", exc)
    return Cycle(rc["cycle"])


def _resolve_colors_for_count(
    colors: ColorLike | ColorSequence | Cycle | Colormap | None,
    count: int,
    target: object,
    axes_id: int | None = None,
) -> list[str]:
    if count <= 0:
        return []

    if colors is None:
        cyc = _resolve_target_cycle(target, axes_id=axes_id)
        return [cyc.color_at(i) for i in range(count)]

    if isinstance(colors, Cycle):
        return [colors.color_at(i) for i in range(count)]

    if isinstance(colors, Colormap):
        return colors.colors(count)

    if isinstance(colors, str):
        s = colors.strip()
        low = s.lower()
        is_single = (
            s.startswith("#")
            or low in _NAMED_COLORS
            or low in ("none", "transparent")
            or (len(s) >= 2 and s[0] in ("c", "C") and s[1:].isdigit())
        )
        if not is_single:
            try:
                cyc = Cycle(s)
                return [cyc.color_at(i) for i in range(count)]
            except (KeyError, TypeError, ValueError) as _exc:
                _LOGGER.debug(
                    "_legends_entries._resolve_colors_for_count: suppressed %s: %s",
                    type(_exc).__name__,
                    _exc,
                )
        # Validate single color (including matplotlib named colors)
        parse_color_rgba(s)
        return [s] * count

    if _is_single_color_sequence(colors):
        hex_col = rgba_to_hex(parse_color_rgba(colors), include_alpha=True)
        return [hex_col] * count

    if isinstance(colors, Sequence) or isinstance(colors, Iterable):
        seq = [_color_to_hex(c) for c in colors]
        if not seq:
            raise ValueError("colors sequence must not be empty")
        return [seq[i % len(seq)] for i in range(count)]

    raise TypeError(f"Unsupported colors specification: {type(colors).__name__}")


def _format_numeric_value(val: float, fmt: str | Callable[[float], str]) -> str:
    clean_val = 0.0 if val == 0.0 else float(val)
    if callable(fmt):
        return str(fmt(clean_val))
    if not isinstance(fmt, str):
        raise TypeError(f"fmt must be a str or callable, got {type(fmt).__name__}")
    if "{" in fmt:
        return fmt.format(clean_val)
    if "%" in fmt:
        return fmt % clean_val
    return format(clean_val, fmt)


def _coerce_entry(
    item: LegendEntry | Mapping[str, Any] | str | tuple[str, Any],
    default_kind: str = "line",
) -> LegendEntry:
    if isinstance(item, LegendEntry):
        return item
    if isinstance(item, Mapping):
        data = dict(item)
        data.setdefault("kind", default_kind)
        return LegendEntry(**data)
    if isinstance(item, tuple) and len(item) == 2:
        return LegendEntry(label=str(item[0]), color=item[1], kind=default_kind)
    raise TypeError(
        f"Expected LegendEntry, dict, or (label, color) tuple, got {type(item).__name__}"
    )


def _normalize_entries(
    entries: Sequence[LegendEntry | Mapping[str, Any] | tuple[str, Any]]
    | Mapping[str, Any],
    default_kind: str = "line",
) -> list[LegendEntry]:
    if isinstance(entries, Mapping):
        out: list[LegendEntry] = []
        for label, val in entries.items():
            if isinstance(val, Mapping):
                spec = dict(val)
                spec.setdefault("label", str(label))
                spec.setdefault("kind", default_kind)
                out.append(LegendEntry(**spec))
            else:
                out.append(LegendEntry(label=str(label), color=val, kind=default_kind))
        return out
    return [_coerce_entry(item, default_kind=default_kind) for item in entries]


def _resolve_target(
    target: Any,
    span_kwargs: Mapping[str, object],
) -> tuple[Any, str, int | None, int | None, int | None, int | None, int | None]:
    """Return `(handle, target_kind, axes_id, r0, r1, c0, c1)` for an `Axes` or `Figure`."""
    handle = getattr(target, "_handle", None)
    if handle is None:
        raise TypeError(
            f"legend target must be a Plotato Axes or Figure, got {type(target).__name__}"
        )

    if hasattr(target, "_id"):
        if span_kwargs:
            unknown = ", ".join(sorted(span_kwargs))
            raise TypeError(
                f"Axes target does not accept figure span arguments: {unknown}"
            )
        return handle, "axes", int(target._id), None, None, None, None

    if hasattr(target, "_resolve_guide_target") and span_kwargs:
        target_kind, axes_id, r0, r1, c0, c1 = target._resolve_guide_target(
            span=span_kwargs.get("span"),
            row=span_kwargs.get("row"),
            col=span_kwargs.get("col"),
            rows=span_kwargs.get("rows"),
            cols=span_kwargs.get("cols"),
            ax=span_kwargs.get("ax"),
        )
        return handle, target_kind, axes_id, r0, r1, c0, c1

    if hasattr(handle, "axes_ids"):
        return handle, "figure", None, None, None, None, None

    raise TypeError(
        f"legend target must be a Plotato Axes or Figure, got {type(target).__name__}"
    )


_LEGEND_STYLE_KEYS = frozenset(
    {
        "ncol",
        "frame",
        "order",
        "center",
        "alphabetize",
        "reverse",
        "facecolor",
        "frame_alpha",
        "framealpha",
        "frame_edgecolor",
        "fancybox",
        "shadow",
        "align",
        "queue",
        "handlelength",
        "handleheight",
        "labelcolor",
        "label_color",
    }
)


def _split_entry_and_legend_kwargs(
    kwargs: dict[str, object],
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    span_kwargs: dict[str, object] = {}
    entry_kwargs: dict[str, object] = {}
    legend_kwargs: dict[str, object] = {}

    for key, val in kwargs.items():
        if key in _TARGET_SPAN_KEYS:
            span_kwargs[key] = val
        elif key in _LEGEND_STYLE_KEYS:
            if key == "framealpha":
                legend_kwargs["frame_alpha"] = val
            elif key == "frame_edgecolor":
                legend_kwargs["edgecolor"] = val
            else:
                legend_kwargs[key] = val
        elif key in _ENTRY_STYLE_KEYS:
            if key == "ec":
                entry_kwargs.setdefault("edgecolor", val)
            elif key == "ls":
                entry_kwargs.setdefault("linestyle", val)
            elif key == "lw":
                entry_kwargs.setdefault("linewidth", val)
            elif key == "ms":
                entry_kwargs.setdefault("markersize", val)
            else:
                entry_kwargs[key] = val
        else:
            raise TypeError(f"Unexpected keyword argument: {key!r}")

    return span_kwargs, entry_kwargs, legend_kwargs


def _resolve_per_label_style(
    spec: object, label: str, idx: int, default: object = None
) -> Any:
    if spec is None:
        return default
    if isinstance(spec, Mapping):
        return spec.get(label, default)
    if isinstance(spec, str):
        return spec
    if isinstance(spec, Sequence):
        return spec[idx % len(spec)] if len(spec) > 0 else default
    return spec
