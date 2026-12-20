"""Semantic legend builders for Plotato following UltraPlot 2.7 conventions."""

from __future__ import annotations

import inspect
import json
import math
import sys
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from .colors import (
    _NAMED_COLORS,
    Colormap,
    Cycle,
    parse_color_rgba,
    rgba_to_hex,
)
from .rc import rc

if TYPE_CHECKING:
    from .axes import Axes
    from .figure import Figure

_VALID_KINDS = frozenset({"line", "marker", "patch", "scatter", "bar"})
_MARKER_ALIASES: dict[str, str] = {
    ".": "o",
}

_ENTRY_STYLE_KEYS = frozenset(
    {
        "alpha",
        "edgecolor",
        "ec",
        "linestyle",
        "ls",
        "linewidth",
        "lw",
        "marker",
        "markers",
        "markersize",
        "ms",
        "hatch",
        "markeredgecolor",
        "mec",
        "markeredgewidth",
        "mew",
        "markerfacecolor",
        "mfc",
        "fill",
        "joinstyle",
    }
)
_TARGET_SPAN_KEYS = frozenset({"span", "row", "col", "rows", "cols", "ax"})

_GEO_SHORTHANDS = frozenset(
    {
        "triangle",
        "hexagon",
        "square",
        "circle",
        "diamond",
        "pentagon",
        "octagon",
        "star",
        "rectangle",
        "polygon",
        "line",
        "point",
    }
)


def _normalize_loc(loc: str | None, default: str = "ur") -> str:
    if loc is None:
        return default
    key = str(loc).strip().lower()
    aliases = {
        "upper right": "ur",
        "upper_right": "ur",
        "best": "ur",
        "upper left": "ul",
        "upper_left": "ul",
        "lower left": "ll",
        "lower_left": "ll",
        "lower right": "lr",
        "lower_right": "lr",
        "upper center": "uc",
        "upper_center": "uc",
        "lower center": "lc",
        "lower_center": "lc",
        "top": "t",
        "outer top": "t",
        "outer_top": "t",
        "bottom": "b",
        "outer bottom": "b",
        "outer_bottom": "b",
        "left": "l",
        "outer left": "l",
        "outer_left": "l",
        "right": "r",
        "outer right": "r",
        "outer_right": "r",
    }
    return aliases.get(key, key)


def _resolve_country_geometry(code: str) -> Any:
    """Resolve an ISO country code (e.g. `'AU'`) via Cartopy's local Natural Earth cache."""
    norm_code = str(code).strip().upper()
    try:
        import cartopy.io.shapereader as shpreader  # type: ignore[import-not-found]
    except Exception as exc:
        raise ValueError(f"Unknown country shorthand: {code!r}") from exc
    try:
        shp_path = shpreader.natural_earth(
            resolution="110m", category="cultural", name="admin_0_countries"
        )
        reader = shpreader.Reader(shp_path)
        for rec in reader.records():
            attrs = rec.attributes
            for field in ("ISO_A2", "ISO_A2_EH", "ADM0_A3", "ISO_A3", "NAME", "ADMIN"):
                val = str(attrs.get(field, "")).strip().upper()
                if val == norm_code:
                    return rec.geometry
    except Exception as exc:
        raise ValueError(f"Unknown country shorthand: {code!r}") from exc
    raise ValueError(f"Unknown country shorthand: {code!r}")


def _active_country_resolver() -> Callable[[str], Any]:
    mp_mod = sys.modules.get("plotato")
    leg_obj = getattr(mp_mod, "legend", None) if mp_mod is not None else None
    custom_fn = (
        getattr(leg_obj, "_resolve_country_geometry", None)
        if leg_obj is not None
        else None
    )
    if callable(custom_fn):
        return custom_fn
    return _resolve_country_geometry


def _is_geometry_spec(val: Any) -> bool:
    if isinstance(val, str):
        low = val.strip().lower()
        return low in _GEO_SHORTHANDS or low.startswith("country:")
    if hasattr(val, "geom_type") or hasattr(val, "vertices"):
        return True
    return False


class _LegendTextProxy:
    """Lightweight Matplotlib Text stand-in exposing `.get_text()`."""

    def __init__(self, text: str) -> None:
        self._text = str(text)

    def get_text(self) -> str:
        return self._text

    def __repr__(self) -> str:
        return f"_LegendTextProxy({self._text!r})"


def _entry_to_mpl_handle(entry: LegendEntry) -> Any:
    try:
        import matplotlib.lines as mlines
        import matplotlib.patches as mpatches
    except Exception:
        return entry
    try:
        fc_rgba = parse_color_rgba(entry.color) if entry.color else (0.0, 0.0, 0.0, 0.0)
    except Exception:
        fc_rgba = (0.12, 0.47, 0.71, 1.0)
    ec_rgba: Any = "none"
    if entry.edgecolor is not None:
        try:
            ec_rgba = parse_color_rgba(entry.edgecolor)
        except Exception:
            ec_rgba = entry.edgecolor
    if entry.kind in ("patch", "bar"):
        return mpatches.Patch(
            facecolor=fc_rgba,
            edgecolor=ec_rgba,
            linewidth=entry.linewidth if entry.linewidth is not None else 1.0,
            linestyle=entry.linestyle or "-",
            hatch=entry.hatch,
            alpha=entry.alpha,
            label=entry.label,
        )
    return mlines.Line2D(
        [],
        [],
        color=fc_rgba,
        marker=entry.marker,
        markersize=entry.markersize if entry.markersize is not None else 6.0,
        linestyle=entry.linestyle
        if entry.linestyle is not None
        else ("None" if entry.kind == "marker" else "-"),
        linewidth=entry.linewidth if entry.linewidth is not None else 1.5,
        alpha=entry.alpha,
        label=entry.label,
    )


class _LegendProxy:
    """Matplotlib-compatible Legend wrapper returned by semantic legend helpers."""

    def __init__(self, target: Any, entries: Sequence[LegendEntry]) -> None:
        self._target = target
        self._entries = list(entries)
        self._texts = [_LegendTextProxy(e.label) for e in self._entries]
        self.legend_handles = [_entry_to_mpl_handle(e) for e in self._entries]

    def get_texts(self) -> list[_LegendTextProxy]:
        return list(self._texts)

    def get_lines(self) -> list[Any]:
        return [h for h in self.legend_handles if not hasattr(h, "get_facecolor")]

    def get_patches(self) -> list[Any]:
        return [h for h in self.legend_handles if hasattr(h, "get_facecolor")]

    def __getattr__(self, name: str) -> Any:
        return getattr(self._target, name)


@dataclass
class LegendEntry:
    """Declarative specification for a single semantic legend swatch and label."""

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
        """Construct a line-kind `LegendEntry`."""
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
        """Construct a marker-kind `LegendEntry`."""
        return cls(
            label=label,
            color=color,
            kind="marker",
            marker=marker,
            markersize=markersize if markersize is not None else ms,
            edgecolor=edgecolor if edgecolor is not None else mec,
            alpha=alpha,
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize this `LegendEntry` to a schema dict accepted by Rust `parse_legend_entries`."""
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


def _is_single_color_sequence(obj: Any) -> bool:
    if isinstance(obj, (tuple, list)) and len(obj) in (3, 4):
        return all(
            isinstance(v, (int, float, np.number)) and not isinstance(v, bool)
            for v in obj
        )
    return False


def _color_to_hex(color: Any) -> str:
    if isinstance(color, str):
        return color
    return rgba_to_hex(parse_color_rgba(color), include_alpha=True)


def _resolve_entry_color_with_alpha(color: Any, alpha: float) -> str:
    if alpha >= 1.0 and isinstance(color, str):
        return color
    r, g, b, a = parse_color_rgba(color)
    return rgba_to_hex((r, g, b, min(1.0, max(0.0, a * alpha))), include_alpha=True)


def _resolve_target_cycle(target: Any, axes_id: int | None = None) -> Cycle:
    """Resolve the active color cycle for `target` (respecting axes/theme overrides)."""
    handle = getattr(target, "_handle", None)
    if handle is not None and hasattr(handle, "to_json"):
        try:
            spec = json.loads(handle.to_json())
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
        except Exception:
            pass
    return Cycle(rc["cycle"])


def _resolve_colors_for_count(
    colors: Sequence[Any] | str | Cycle | Colormap | None,
    count: int,
    target: Any,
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
            except Exception:
                pass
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
    item: LegendEntry | Mapping[str, Any] | tuple[str, Any], default_kind: str = "line"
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
    span_kwargs: dict[str, Any],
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


def _item_has_label(item: Any) -> bool:
    if not isinstance(item, Mapping):
        return False
    if item.get("label") is not None:
        return True
    if len(item) == 1:
        inner = next(iter(item.values()))
        if isinstance(inner, Mapping) and inner.get("label") is not None:
            return True
    return False


def _axes_has_labeled_items(ax: Mapping[str, Any]) -> bool:
    if any(_item_has_label(s) for s in ax.get("series", ())):
        return True
    if any(_item_has_label(p) for p in ax.get("patches", ())):
        return True
    for twin_key in ("twin_x", "twin_y"):
        twin = ax.get(twin_key)
        if isinstance(twin, Mapping) and _axes_has_labeled_items(twin):
            return True
    for inset in ax.get("insets", ()):
        ins_ax = inset.get("axes") if isinstance(inset, Mapping) else None
        if isinstance(ins_ax, Mapping) and _axes_has_labeled_items(ins_ax):
            return True
    return False


def _pick_carrier_axes_id(
    handle: Any,
    target_kind: str,
    axes_id: int | None,
    r0: int | None,
    r1: int | None,
    c0: int | None,
    c1: int | None,
) -> int:
    if target_kind == "axes" and axes_id is not None:
        return int(axes_id)

    ax_ids: list[int] = list(handle.axes_ids())
    if not ax_ids:
        raise ValueError("Figure has no axes available to host legend entries")

    if hasattr(handle, "to_json"):
        try:
            spec = json.loads(handle.to_json())
            candidates: list[dict[str, Any]] = []
            for ax in spec.get("axes", ()):
                if target_kind == "span" and None not in (r0, r1, c0, c1):
                    cell = ax.get("cell") or {}
                    row = int(cell.get("row", 0))
                    col = int(cell.get("col", 0))
                    if not (r0 <= row <= r1 and c0 <= col <= c1):  # type: ignore[operator]
                        continue
                candidates.append(ax)
            if not candidates:
                candidates = list(spec.get("axes", ()))
            for ax in candidates:
                if not _axes_has_labeled_items(ax):
                    return int(ax["id"])
            if candidates:
                return int(candidates[0]["id"])
        except Exception:
            pass

    return int(ax_ids[0])


def _handle_supports_custom_entries(handle: Any) -> bool:
    try:
        sig = inspect.signature(handle.add_legend)
        return "entries" in sig.parameters
    except (TypeError, ValueError):
        return False


def _serialize_entry(entry: LegendEntry) -> dict[str, Any]:
    return entry.to_dict()


def _register_proxy_series(handle: Any, carrier_ax_id: int, entry: LegendEntry) -> None:
    """Register a zero-point labeled proxy series on `carrier_ax_id` for `entry`."""
    eff_color = _resolve_entry_color_with_alpha(entry.color, entry.alpha)
    if entry.kind == "line":
        handle.add_line(
            carrier_ax_id,
            [],
            [],
            label=entry.label,
            color=eff_color,
            linewidth=entry.linewidth,
            linestyle=entry.linestyle,
            marker=entry.marker,
            markersize=entry.markersize,
            alpha=float(entry.alpha),
        )
    elif entry.kind in ("marker", "scatter"):
        sizes_arg = float(entry.markersize) if entry.markersize is not None else None
        if sizes_arg is not None and sizes_arg <= 0.0:
            sizes_arg = None
        handle.add_scatter(
            carrier_ax_id,
            [],
            [],
            sizes=sizes_arg,
            color=eff_color,
            marker=entry.marker or "o",
            edgecolor=entry.edgecolor,
            alpha=float(entry.alpha),
            label=entry.label,
        )
    elif entry.kind in ("patch", "bar"):
        handle.add_bar(
            carrier_ax_id,
            [],
            [],
            color=eff_color,
            edgecolor=entry.edgecolor,
            alpha=float(entry.alpha),
            label=entry.label,
            hatch=entry.hatch,
        )
    else:
        raise ValueError(f"Unsupported LegendEntry kind: {entry.kind!r}")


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
    }
)


def _split_entry_and_legend_kwargs(
    kwargs: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    span_kwargs: dict[str, Any] = {}
    entry_kwargs: dict[str, Any] = {}
    legend_kwargs: dict[str, Any] = {}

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
    spec: Any, label: str, idx: int, default: Any = None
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


def entrylegend(
    target: Axes | Figure,
    entries: Sequence[LegendEntry | Mapping[str, Any] | tuple[str, Any]]
    | Mapping[str, Any],
    *,
    loc: str = "ur",
    title: str | None = None,
    ncols: int | None = None,
    ncol: int | None = None,
    frameon: bool | None = None,
    fontsize: float | None = None,
    order: str | None = None,
    center: bool | None = None,
    alphabetize: bool | None = None,
    reverse: bool | None = None,
    facecolor: Any = None,
    edgecolor: Any = None,
    frame_alpha: float | None = None,
    add: bool = True,
    **kwargs: Any,
) -> Any:
    """Add a legend constructed from explicit `LegendEntry` items to an `Axes` or `Figure`."""
    span_kwargs: dict[str, Any] = {}
    extra_frame = kwargs.pop("frame", None)
    extra_frame_alpha = kwargs.pop("framealpha", None)
    for k in ("fancybox", "shadow", "align", "queue", "handlelength", "handleheight"):
        kwargs.pop(k, None)
    for k in list(kwargs):
        if k in _TARGET_SPAN_KEYS:
            span_kwargs[k] = kwargs.pop(k)
    if kwargs:
        unknown = ", ".join(sorted(kwargs))
        raise TypeError(f"entrylegend() got unexpected keyword argument(s): {unknown}")

    entry_list = _normalize_entries(entries)
    if not add:
        return entry_list, [e.label for e in entry_list]

    eff_loc = _normalize_loc(loc, "ur")
    eff_frameon = frameon if frameon is not None else extra_frame
    eff_frame_alpha = frame_alpha if frame_alpha is not None else extra_frame_alpha
    cols = ncols if ncols is not None else ncol
    eff_facecolor = _color_to_hex(facecolor) if facecolor is not None else None
    eff_edgecolor = _color_to_hex(edgecolor) if edgecolor is not None else None

    handle, target_kind, axes_id, r0, r1, c0, c1 = _resolve_target(target, span_kwargs)

    extra_legend_kw: dict[str, Any] = {}
    try:
        add_leg_params = inspect.signature(handle.add_legend).parameters
    except (TypeError, ValueError):
        add_leg_params = {}
    candidate_extra = {
        "order": str(order) if order is not None else None,
        "center": bool(center) if center is not None else None,
        "alphabetize": bool(alphabetize) if alphabetize is not None else None,
        "reverse": bool(reverse) if reverse is not None else None,
        "facecolor": eff_facecolor,
        "edgecolor": eff_edgecolor,
        "frame_alpha": float(eff_frame_alpha) if eff_frame_alpha is not None else None,
    }
    for ek, ev in candidate_extra.items():
        if ev is not None and (not add_leg_params or ek in add_leg_params):
            extra_legend_kw[ek] = ev

    if _handle_supports_custom_entries(handle):
        try:
            handle.add_legend(
                target_kind=target_kind,
                axes_id=axes_id,
                row_start=r0,
                row_end=r1,
                col_start=c0,
                col_end=c1,
                loc=eff_loc,
                title=title,
                ncols=cols,
                frameon=eff_frameon,
                fontsize=fontsize,
                entries=[e.to_dict() for e in entry_list],
                **extra_legend_kw,
            )
            return _LegendProxy(target, entry_list)
        except TypeError:
            pass

    carrier_ax_id = _pick_carrier_axes_id(handle, target_kind, axes_id, r0, r1, c0, c1)
    for entry in entry_list:
        _register_proxy_series(handle, carrier_ax_id, entry)

    auto_ids = [carrier_ax_id] if target_kind != "axes" else None
    handle.add_legend(
        target_kind=target_kind,
        axes_id=axes_id,
        row_start=r0,
        row_end=r1,
        col_start=c0,
        col_end=c1,
        loc=eff_loc,
        title=title,
        ncols=cols,
        frameon=eff_frameon,
        fontsize=fontsize,
        auto_entries_from_axes_ids=auto_ids,
        **extra_legend_kw,
    )
    return _LegendProxy(target, entry_list)


def catlegend(
    target: Axes | Figure,
    labels: Sequence[str] | Mapping[str, Any],
    colors: Sequence[Any] | Mapping[str, Any] | str | Cycle | Colormap | None = None,
    *,
    kind: str = "marker",
    loc: str = "ur",
    title: str | None = None,
    ncols: int | None = None,
    frameon: bool | None = None,
    fontsize: float | None = None,
    color: Any = None,
    line: bool | None = None,
    handle_kw: Mapping[str, Any] | None = None,
    add: bool = True,
    **kwargs: Any,
) -> Any:
    """Add a categorical legend mapping `labels` (or a `dict[label, color]`) to swatches."""
    merged_kw = dict(handle_kw) if handle_kw is not None else {}
    merged_kw.update(kwargs)
    span_kwargs, entry_kwargs, legend_kwargs = _split_entry_and_legend_kwargs(merged_kw)
    _, _, axes_id, _, _, _, _ = _resolve_target(target, span_kwargs)
    if frameon is None:
        frameon = False
    if line is True and kind == "marker":
        kind = "line"

    eff_colors = colors if colors is not None else color
    markers_spec = entry_kwargs.pop("markers", entry_kwargs.pop("marker", None))

    if isinstance(labels, Mapping):
        label_list = [str(k) for k in labels.keys()]
        if isinstance(eff_colors, Mapping):
            resolved_colors = [
                _color_to_hex(eff_colors.get(lbl, v))
                for lbl, v in zip(label_list, labels.values())
            ]
        elif eff_colors is not None:
            resolved_colors = _resolve_colors_for_count(
                eff_colors, len(label_list), target, axes_id=axes_id
            )
        else:
            resolved_colors = [_color_to_hex(v) for v in labels.values()]
    else:
        label_list = [str(lbl) for lbl in labels]
        if isinstance(eff_colors, Mapping):
            fallback = _resolve_colors_for_count(
                None, len(label_list), target, axes_id=axes_id
            )
            resolved_colors = [
                _color_to_hex(eff_colors[lbl]) if lbl in eff_colors else fallback[i]
                for i, lbl in enumerate(label_list)
            ]
        else:
            resolved_colors = _resolve_colors_for_count(
                eff_colors, len(label_list), target, axes_id=axes_id
            )

    entries: list[LegendEntry] = []
    for i, (lbl, col) in enumerate(zip(label_list, resolved_colors)):
        per_kw = dict(entry_kwargs)
        per_kw.pop("fill", None)
        per_kw.pop("joinstyle", None)
        mec_val = per_kw.pop("markeredgecolor", per_kw.pop("mec", None))
        per_kw.pop("markeredgewidth", None)
        per_kw.pop("mew", None)
        mfc_val = per_kw.pop("markerfacecolor", per_kw.pop("mfc", None))
        if mec_val is not None and "edgecolor" not in per_kw:
            per_kw["edgecolor"] = _resolve_per_label_style(
                mec_val, lbl, i, default=None
            )
        if mfc_val is not None:
            resolved_mfc = _resolve_per_label_style(mfc_val, lbl, i, default=None)
            if resolved_mfc is not None:
                col = _color_to_hex(resolved_mfc)
        for style_k in (
            "markersize",
            "linewidth",
            "linestyle",
            "alpha",
            "edgecolor",
            "hatch",
        ):
            if style_k in per_kw:
                raw_v = per_kw[style_k]
                if isinstance(raw_v, (list, tuple, Mapping)) and not isinstance(
                    raw_v, (str, bytes)
                ):
                    per_kw[style_k] = _resolve_per_label_style(
                        raw_v, lbl, i, default=None
                    )
        mk = _resolve_per_label_style(markers_spec, lbl, i, default=None)
        if mk is not None:
            per_kw["marker"] = mk
        entries.append(LegendEntry(label=lbl, color=col, kind=kind, **per_kw))

    return entrylegend(
        target,
        entries,
        loc=loc,
        title=title,
        ncols=ncols,
        frameon=frameon,
        fontsize=fontsize,
        add=add,
        **span_kwargs,
        **legend_kwargs,
    )


def _normalize_scalar(
    val: float,
    lo: float,
    hi: float,
    norm: Any = None,
) -> float:
    if not math.isfinite(val):
        return 0.0
    if norm is not None:
        kind = getattr(norm, "kind", None)
        if kind == "log":
            if val <= 0.0 or lo <= 0.0 or hi <= 0.0:
                raise ValueError("LogNorm requires strictly positive values and bounds")
            lmin = math.log(lo)
            lmax = math.log(hi)
            if lmax <= lmin:
                return 0.5
            return min(1.0, max(0.0, (math.log(val) - lmin) / (lmax - lmin)))
        if kind == "twoslope":
            vc = float(norm.vcenter)
            if val <= vc:
                return (
                    0.5
                    if vc <= lo
                    else min(0.5, max(0.0, 0.5 * (val - lo) / (vc - lo)))
                )
            return (
                0.5
                if hi <= vc
                else min(1.0, max(0.5, 0.5 + 0.5 * (val - vc) / (hi - vc)))
            )
        if kind == "boundary":
            bounds = list(norm.boundaries)
            if len(bounds) < 2:
                return 0.5
            nbins = len(bounds) - 1
            if val <= bounds[0]:
                idx = 0
            elif val >= bounds[-1]:
                idx = nbins - 1
            else:
                idx = 0
                for b_idx in range(nbins):
                    if bounds[b_idx] <= val < bounds[b_idx + 1]:
                        idx = b_idx
                        break
            return 0.5 if nbins <= 1 else idx / float(nbins - 1)
        if callable(norm):
            t = float(norm(val))
            return 0.0 if not math.isfinite(t) else min(1.0, max(0.0, t))

    if hi <= lo:
        return 0.5
    return min(1.0, max(0.0, (val - lo) / (hi - lo)))


def numlegend(
    target: Axes | Figure,
    values: Sequence[float] | np.ndarray | None = None,
    *,
    cmap: str | Colormap | None = None,
    vmin: float | None = None,
    vmax: float | None = None,
    n: int = 5,
    fmt: str | Callable[[float], str] = "{:.2g}",
    kind: str = "patch",
    loc: str = "ur",
    title: str | None = None,
    ncols: int | None = None,
    frameon: bool | None = None,
    fontsize: float | None = None,
    handle_kw: Mapping[str, Any] | None = None,
    add: bool = True,
    **kwargs: Any,
) -> Any:
    """Add a discrete numeric-level legend sampling `Colormap(cmap)` across `values` or `[vmin, vmax]`."""
    norm = kwargs.pop("norm", None)
    explicit_labels = kwargs.pop("labels", None)
    merged_kw = dict(handle_kw) if handle_kw is not None else {}
    merged_kw.update(kwargs)
    span_kwargs, entry_kwargs, legend_kwargs = _split_entry_and_legend_kwargs(merged_kw)
    for drop_k in (
        "markers",
        "fill",
        "joinstyle",
        "markeredgecolor",
        "mec",
        "markeredgewidth",
        "mew",
        "markerfacecolor",
        "mfc",
    ):
        entry_kwargs.pop(drop_k, None)

    last_mappable = getattr(target, "_last_mappable", None)
    if cmap is None:
        eff_cmap: str | Colormap = (
            last_mappable.colormap
            if last_mappable is not None and getattr(last_mappable, "colormap", None)
            else "Viridis"
        )
    else:
        eff_cmap = cmap

    if values is None:
        if norm is not None and hasattr(norm, "boundaries"):
            vals = [float(b) for b in norm.boundaries]
        else:
            lo_samp = (
                float(vmin)
                if vmin is not None
                else (
                    float(norm.vmin)
                    if norm is not None and getattr(norm, "vmin", None) is not None
                    else (
                        float(last_mappable.vmin) if last_mappable is not None else 0.0
                    )
                )
            )
            hi_samp = (
                float(vmax)
                if vmax is not None
                else (
                    float(norm.vmax)
                    if norm is not None and getattr(norm, "vmax", None) is not None
                    else (
                        float(last_mappable.vmax) if last_mappable is not None else 1.0
                    )
                )
            )
            count = max(2, int(n))
            if getattr(norm, "kind", None) == "log" and lo_samp > 0.0 and hi_samp > 0.0:
                sampled = np.geomspace(lo_samp, hi_samp, count)
            else:
                sampled = np.linspace(lo_samp, hi_samp, count)
            vals = [
                0.0 if abs(float(v)) < 1e-12 else round(float(v), 12) for v in sampled
            ]
    else:
        arr = np.asarray(values, dtype=np.float64).ravel()
        vals = [float(v) for v in arr]

    if explicit_labels is not None:
        lbl_list = [str(lbl) for lbl in explicit_labels]
        if len(lbl_list) != len(vals):
            raise ValueError(
                f"labels length ({len(lbl_list)}) does not match values length ({len(vals)})"
            )
    else:
        lbl_list = [_format_numeric_value(v, fmt) for v in vals]

    finite_vals = [v for v in vals if math.isfinite(v)]
    if vmin is not None:
        lo = float(vmin)
    elif norm is not None and getattr(norm, "vmin", None) is not None:
        lo = float(norm.vmin)
    else:
        lo = min(finite_vals) if finite_vals else 0.0

    if vmax is not None:
        hi = float(vmax)
    elif norm is not None and getattr(norm, "vmax", None) is not None:
        hi = float(norm.vmax)
    else:
        hi = max(finite_vals) if finite_vals else 1.0

    cm = eff_cmap if isinstance(eff_cmap, Colormap) else Colormap(eff_cmap)

    entries = [
        LegendEntry(
            label=lbl,
            color=cm.sample(_normalize_scalar(v, lo, hi, norm=norm)),
            kind=kind,
            **entry_kwargs,
        )
        for v, lbl in zip(vals, lbl_list)
    ]
    return entrylegend(
        target,
        entries,
        loc=loc,
        title=title,
        ncols=ncols,
        frameon=frameon,
        fontsize=fontsize,
        add=add,
        **span_kwargs,
        **legend_kwargs,
    )


def sizelegend(
    target: Axes | Figure,
    sizes: Sequence[float] | np.ndarray | None = None,
    *,
    values: Sequence[float] | np.ndarray | None = None,
    labels: Sequence[str] | None = None,
    vmin: float | None = None,
    vmax: float | None = None,
    smin: float | None = None,
    smax: float | None = None,
    scale: float | None = None,
    area: bool = True,
    area_size: bool | None = None,
    absolute_size: bool | None = None,
    minsize: float | None = None,
    n: int = 4,
    color: Any = "#1f77b4",
    marker: str = "o",
    fmt: str | Callable[[float], str] = "{:g}",
    loc: str = "ur",
    title: str | None = None,
    ncols: int | None = None,
    frameon: bool | None = None,
    fontsize: float | None = None,
    handle_kw: Mapping[str, Any] | None = None,
    add: bool = True,
    **kwargs: Any,
) -> Any:
    """Add a marker-size legend showing scaled markers for each size/value."""
    merged_kw = dict(handle_kw) if handle_kw is not None else {}
    merged_kw.update(kwargs)
    span_kwargs, entry_kwargs, legend_kwargs = _split_entry_and_legend_kwargs(merged_kw)
    entry_kwargs.pop("marker", None)
    entry_kwargs.pop("markers", None)
    entry_kwargs.pop("markersize", None)
    for drop_k in (
        "fill",
        "joinstyle",
        "markeredgecolor",
        "mec",
        "markeredgewidth",
        "mew",
        "markerfacecolor",
        "mfc",
    ):
        entry_kwargs.pop(drop_k, None)

    src = values if values is not None else sizes
    if src is None:
        if vmin is not None or vmax is not None:
            lo_v = float(vmin) if vmin is not None else 0.0
            hi_v = float(vmax) if vmax is not None else 1.0
            size_vals = [
                0.0 if abs(float(v)) < 1e-12 else round(float(v), 12)
                for v in np.linspace(lo_v, hi_v, max(2, int(n)))
            ]
        elif smin is not None or smax is not None:
            lo_s = float(smin) if smin is not None else 16.0
            hi_s = float(smax) if smax is not None else 144.0
            size_vals = [
                0.0 if abs(float(v)) < 1e-12 else round(float(v), 12)
                for v in np.linspace(lo_s, hi_s, max(2, int(n)))
            ]
        else:
            raise ValueError("sizelegend() requires `sizes`/`values` or `vmin`/`vmax`")
    else:
        size_vals = [float(s) for s in np.asarray(src, dtype=np.float64).ravel()]

    has_size_mapping = smin is not None or smax is not None
    for s in size_vals:
        if not math.isfinite(s) or (not has_size_mapping and s < 0.0):
            raise ValueError(f"sizelegend sizes must be finite and >= 0, got {s!r}")

    if labels is not None:
        lbl_list = [str(lbl) for lbl in labels]
        if len(lbl_list) != len(size_vals):
            raise ValueError(
                f"labels length ({len(lbl_list)}) does not match sizes length ({len(size_vals)})"
            )
    else:
        lbl_list = [_format_numeric_value(s, fmt) for s in size_vals]

    if has_size_mapping and size_vals:
        v_lo = float(vmin) if vmin is not None else min(size_vals)
        v_hi = float(vmax) if vmax is not None else max(size_vals)
        s_lo = float(smin) if smin is not None else 16.0
        s_hi = float(smax) if smax is not None else 144.0
        eff_sizes = [
            max(
                0.0,
                s_lo
                + ((v - v_lo) / (v_hi - v_lo) if v_hi > v_lo else 0.5) * (s_hi - s_lo),
            )
            for v in size_vals
        ]
    else:
        eff_sizes = [max(0.0, v) for v in size_vals]

    if scale is not None:
        sc = float(scale)
        eff_sizes = [max(0.0, s * sc) for s in eff_sizes]

    markersizes = [math.sqrt(s) if area else s for s in eff_sizes]

    hex_color = _color_to_hex(color)
    resolved_marker = _MARKER_ALIASES.get(marker, marker)

    entries = [
        LegendEntry(
            label=lbl,
            color=hex_color,
            kind="marker",
            marker=resolved_marker,
            markersize=ms,
            **entry_kwargs,
        )
        for ms, lbl in zip(markersizes, lbl_list)
    ]
    return entrylegend(
        target,
        entries,
        loc=loc,
        title=title,
        ncols=ncols,
        frameon=frameon,
        fontsize=fontsize,
        add=add,
        **span_kwargs,
        **legend_kwargs,
    )


def geolegend(
    target: Axes | Figure,
    entries_or_labels: Sequence[LegendEntry | Mapping[str, Any] | tuple[str, Any] | str]
    | Mapping[str, Any],
    colors: Sequence[Any] | str | Cycle | Colormap | None = None,
    *,
    labels: Sequence[str] | None = None,
    hatches: Sequence[str | None] | str | None = None,
    facecolor: Any = None,
    country_reso: str = "110m",
    country_territories: bool = False,
    country_proj: Any = None,
    handlesize: float | None = None,
    handle_kw: Mapping[str, Any] | None = None,
    add: bool = True,
    loc: str = "ur",
    title: str | None = None,
    ncols: int | None = None,
    frameon: bool | None = None,
    fontsize: float | None = None,
    **kwargs: Any,
) -> Any:
    """Add a geographic / choropleth patch legend supporting facecolors, hatches, and geometry shorthands."""
    merged_kw = dict(handle_kw) if handle_kw is not None else {}
    merged_kw.update(kwargs)
    span_kwargs, entry_kwargs, legend_kwargs = _split_entry_and_legend_kwargs(merged_kw)
    for drop_k in (
        "markers",
        "fill",
        "joinstyle",
        "markeredgecolor",
        "mec",
        "markeredgewidth",
        "mew",
        "markerfacecolor",
        "mfc",
    ):
        entry_kwargs.pop(drop_k, None)
    _, _, axes_id, _, _, _, _ = _resolve_target(target, span_kwargs)

    # Note: legend_kwargs["facecolor"] is for the legend box only when not passed for patches;
    # in geolegend, `facecolor=` is a patch entry style (e.g. `facecolor="none"`).
    eff_patch_fc = _color_to_hex(facecolor) if facecolor is not None else None

    def _resolve_hatch(idx: int) -> str | None:
        if hatches is None:
            return entry_kwargs.get("hatch")
        if isinstance(hatches, str):
            return hatches
        hatch_seq = list(hatches)
        if not hatch_seq:
            return entry_kwargs.get("hatch")
        return hatch_seq[idx % len(hatch_seq)]

    def _resolve_geo_spec(spec_val: Any) -> None:
        if isinstance(spec_val, str) and spec_val.strip().lower().startswith(
            "country:"
        ):
            code = spec_val.split(":", 1)[1].strip()
            _active_country_resolver()(code)

    if isinstance(entries_or_labels, Mapping):
        items = list(entries_or_labels.items())
        override_colors = (
            _resolve_colors_for_count(colors, len(items), target, axes_id=axes_id)
            if colors is not None
            else None
        )
        entries: list[LegendEntry] = []
        for i, (label, val) in enumerate(items):
            if isinstance(val, Mapping):
                spec = dict(entry_kwargs)
                spec.update(val)
                spec.setdefault("label", str(label))
                spec.setdefault("kind", "patch")
                if override_colors is not None:
                    spec["color"] = override_colors[i]
                if spec.get("hatch") is None:
                    spec["hatch"] = _resolve_hatch(i)
                entries.append(LegendEntry(**spec))
            elif _is_geometry_spec(val):
                _resolve_geo_spec(val)
                col = (
                    override_colors[i]
                    if override_colors is not None
                    else (eff_patch_fc or "none")
                )
                spec = dict(entry_kwargs)
                spec.setdefault("hatch", _resolve_hatch(i))
                entries.append(
                    LegendEntry(label=str(label), color=col, kind="patch", **spec)
                )
            else:
                col = (
                    override_colors[i]
                    if override_colors is not None
                    else _color_to_hex(val)
                )
                spec = dict(entry_kwargs)
                spec.setdefault("hatch", _resolve_hatch(i))
                entries.append(
                    LegendEntry(label=str(label), color=col, kind="patch", **spec)
                )
    else:
        raw_items = list(entries_or_labels)
        are_structured = any(
            isinstance(x, (LegendEntry, Mapping, tuple)) for x in raw_items
        )
        if are_structured:
            override_colors = (
                _resolve_colors_for_count(
                    colors, len(raw_items), target, axes_id=axes_id
                )
                if colors is not None
                else None
            )
            entries = []
            for i, raw_item in enumerate(raw_items):
                if (
                    isinstance(raw_item, tuple)
                    and len(raw_item) in (2, 3)
                    and _is_geometry_spec(raw_item[1])
                ):
                    lbl = str(raw_item[0])
                    _resolve_geo_spec(raw_item[1])
                    col = (
                        override_colors[i]
                        if override_colors is not None
                        else (eff_patch_fc or "none")
                    )
                    spec = dict(entry_kwargs)
                    spec.setdefault("hatch", _resolve_hatch(i))
                    entries.append(
                        LegendEntry(label=lbl, color=col, kind="patch", **spec)
                    )
                    continue
                e = _coerce_entry(raw_item, default_kind="patch")
                entries.append(
                    LegendEntry(
                        label=e.label,
                        color=override_colors[i]
                        if override_colors is not None
                        else e.color,
                        kind=e.kind,
                        linestyle=e.linestyle,
                        linewidth=e.linewidth,
                        marker=e.marker,
                        markersize=e.markersize,
                        alpha=e.alpha
                        if "alpha" not in entry_kwargs
                        else entry_kwargs["alpha"],
                        edgecolor=e.edgecolor
                        if e.edgecolor is not None
                        else entry_kwargs.get("edgecolor"),
                        hatch=e.hatch if e.hatch is not None else _resolve_hatch(i),
                    )
                )
        elif raw_items and all(_is_geometry_spec(x) for x in raw_items):
            for x in raw_items:
                _resolve_geo_spec(x)
            lbls = (
                [str(l) for l in labels]
                if labels is not None
                else [str(x) for x in raw_items]
            )
            resolved_colors = (
                _resolve_colors_for_count(colors, len(lbls), target, axes_id=axes_id)
                if colors is not None
                else [eff_patch_fc or "none"] * len(lbls)
            )
            entries = []
            for i, (lbl, col) in enumerate(zip(lbls, resolved_colors)):
                spec = dict(entry_kwargs)
                if spec.get("hatch") is None:
                    spec["hatch"] = _resolve_hatch(i)
                entries.append(LegendEntry(label=lbl, color=col, kind="patch", **spec))
        else:
            label_list = [str(lbl) for lbl in raw_items]
            resolved_colors = _resolve_colors_for_count(
                colors, len(label_list), target, axes_id=axes_id
            )
            entries = []
            for i, (lbl, col) in enumerate(zip(label_list, resolved_colors)):
                spec = dict(entry_kwargs)
                if spec.get("hatch") is None:
                    spec["hatch"] = _resolve_hatch(i)
                entries.append(LegendEntry(label=lbl, color=col, kind="patch", **spec))

    return entrylegend(
        target,
        entries,
        loc=loc,
        title=title,
        ncols=ncols,
        frameon=frameon,
        fontsize=fontsize,
        add=add,
        **span_kwargs,
        **legend_kwargs,
    )


# ----------------------------------------------------------------------
# Handle & Series Extraction Helpers (shared by Figure.legend & Axes.legend)
# ----------------------------------------------------------------------

_RUST_LINESTYLE_MAP: dict[str, str] = {
    "solid": "-",
    "dashed": "--",
    "dotted": ":",
    "dashdot": "-.",
    "dash_dot": "-.",
}

_RUST_MARKER_MAP: dict[str, str] = {
    "circle": "o",
    "square": "s",
    "triangleup": "^",
    "triangle_up": "^",
    "triangledown": "v",
    "triangle_down": "v",
    "diamond": "D",
    "plus": "+",
    "cross": "x",
    "star": "*",
    "pentagon": "p",
    "hexagon": "h",
    "point": ".",
}


def _rgba_dict_to_hex(col: Any) -> str | None:
    """Convert a Rust `Color` JSON dict `{r, g, b, a}` or color string to hex."""
    if col is None:
        return None
    if isinstance(col, str):
        return col
    if isinstance(col, Mapping) and {"r", "g", "b"}.issubset(col):
        a = float(col.get("a", 1.0))
        return rgba_to_hex(
            (float(col["r"]), float(col["g"]), float(col["b"]), a),
            include_alpha=(a < 0.999),
        )
    return None


def _coerce_handle_color(val: Any) -> str | None:
    if val is None:
        return None
    if isinstance(val, str):
        return val
    if isinstance(val, Mapping) and {"r", "g", "b"}.issubset(val):
        return _rgba_dict_to_hex(val)
    if isinstance(val, np.ndarray):
        if val.ndim == 2 and val.shape[0] > 0:
            val = val[0]
        if val.ndim == 1 and val.size in (3, 4):
            vals = tuple(float(x) for x in val)
            return rgba_to_hex(vals, include_alpha=(len(vals) == 4 and vals[3] < 0.999))
        return None
    if isinstance(val, (tuple, list)):
        if len(val) in (3, 4) and all(
            isinstance(v, (int, float, np.number)) and not isinstance(v, bool)
            for v in val
        ):
            vals = tuple(float(x) for x in val)
            return rgba_to_hex(vals, include_alpha=(len(vals) == 4 and vals[3] < 0.999))
        if len(val) > 0:
            return _coerce_handle_color(val[0])
    return None


def _extract_mappable_color(
    cmap_name: Any,
    custom_cmaps: Mapping[str, Any] | None = None,
) -> str:
    """Extract a representative legend swatch hex color for a colormap or monochrome contour cmap."""
    if isinstance(cmap_name, str) and cmap_name:
        if cmap_name.startswith("__mono_dash_") or cmap_name.startswith(
            "__mono_solid_"
        ):
            raw_hex = cmap_name.rsplit("_", 1)[-1]
            if len(raw_hex) in (6, 8):
                return f"#{raw_hex}"
        if custom_cmaps and cmap_name in custom_cmaps:
            lut = custom_cmaps[cmap_name]
            if isinstance(lut, Sequence) and len(lut) > 0:
                mid = lut[len(lut) // 2]
                if isinstance(mid, Sequence) and len(mid) >= 3:
                    r, g, b = (
                        float(mid[0]) / 255.0,
                        float(mid[1]) / 255.0,
                        float(mid[2]) / 255.0,
                    )
                    a = float(mid[3]) / 255.0 if len(mid) >= 4 else 1.0
                    return rgba_to_hex((r, g, b, a), include_alpha=(a < 0.999))
        try:
            return Colormap(cmap_name).sample(0.5)
        except Exception:
            pass
    return "#1f77b4"


def _find_axes_spec_by_id(
    spec_doc: Mapping[str, Any], axes_id: int
) -> Mapping[str, Any] | None:
    """Recursively locate an `AxesSpec` dict by `id` (including twins, panels, and insets)."""

    def _walk(ax_d: Any) -> Mapping[str, Any] | None:
        if not isinstance(ax_d, Mapping):
            return None
        if int(ax_d.get("id", -1)) == axes_id:
            return ax_d
        for twin_k in ("twin_x", "twin_y"):
            found = _walk(ax_d.get(twin_k))
            if found is not None:
                return found
        for p in ax_d.get("panels", ()):
            if isinstance(p, Mapping):
                found = _walk(p.get("axes"))
                if found is not None:
                    return found
        for ins in ax_d.get("insets", ()):
            if isinstance(ins, Mapping):
                found = _walk(ins.get("axes"))
                if found is not None:
                    return found
        return None

    for ax_d in spec_doc.get("axes", ()):
        found = _walk(ax_d)
        if found is not None:
            return found
    return None


def _series_variant_to_entry(
    ser: Any,
    custom_cmaps: Mapping[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Convert a serialized Rust `SeriesSpec` dict into a legend entry dict."""
    if not isinstance(ser, Mapping) or len(ser) != 1:
        return None
    variant, inner = next(iter(ser.items()))
    if not isinstance(inner, Mapping):
        return None
    vlow = str(variant).strip().lower()
    entry: dict[str, Any] = {}

    if vlow == "contour":
        is_filled = bool(inner.get("filled", False))
        entry["kind"] = "patch" if is_filled else "line"
        entry["color"] = _extract_mappable_color(inner.get("colormap"), custom_cmaps)
        if not is_filled and inner.get("linewidth") is not None:
            entry["linewidth"] = float(inner["linewidth"])
    elif vlow in ("quadmesh", "image", "heatmap"):
        entry["kind"] = "patch"
        entry["color"] = _extract_mappable_color(inner.get("colormap"), custom_cmaps)
    elif vlow in ("fillbetween", "bar", "histogram", "boxplot", "violinplot"):
        entry["kind"] = "patch"
        col = _rgba_dict_to_hex(inner.get("color"))
        if col is not None:
            entry["color"] = col
    elif vlow == "scatter":
        entry["kind"] = "marker"
        col = _rgba_dict_to_hex(inner.get("color"))
        if col is not None:
            entry["color"] = col
    else:
        entry["kind"] = "line"
        col = _rgba_dict_to_hex(inner.get("color"))
        if col is not None:
            entry["color"] = col

    lbl = inner.get("label")
    if lbl is not None and str(lbl) and not str(lbl).startswith("_"):
        entry["label"] = str(lbl)
    if inner.get("linewidth") is not None and entry["kind"] == "line":
        entry["linewidth"] = float(inner["linewidth"])
    ls = inner.get("linestyle")
    if isinstance(ls, str):
        mapped_ls = _RUST_LINESTYLE_MAP.get(ls.strip().lower())
        if mapped_ls is not None:
            entry["linestyle"] = mapped_ls
    mk = inner.get("marker")
    if isinstance(mk, str) and mk.strip().lower() != "none":
        entry["marker"] = _RUST_MARKER_MAP.get(mk.strip().lower(), mk)
    if inner.get("markersize") is not None:
        entry["markersize"] = float(inner["markersize"])
    ec = _rgba_dict_to_hex(inner.get("edgecolor"))
    if ec is not None:
        entry["edgecolor"] = ec
    ht = inner.get("hatch")
    if isinstance(ht, str) and ht and ht.strip().lower() != "none":
        entry["hatch"] = ht
    al = inner.get("alpha")
    if isinstance(al, (int, float, np.number)):
        entry["alpha"] = float(al)
    return entry


def _resolve_artist_handle_from_spec(
    h: Any,
    figure_spec_cache: dict[str, Any],
) -> dict[str, Any]:
    """Recover resolved Rust cycle color and style for an `_ArtistHandle` whose `color` is `None`."""
    by_handle = figure_spec_cache.setdefault("by_handle", {})
    hid = id(h)
    if hid in by_handle:
        return dict(by_handle[hid])

    ax = getattr(h, "_ax", None)
    handle = getattr(ax, "_handle", None) if ax is not None else None
    ax_id = getattr(ax, "_id", None) if ax is not None else None
    if handle is None or ax_id is None or not hasattr(handle, "to_json"):
        return {}

    docs_cache = figure_spec_cache.setdefault("docs", {})
    handle_key = id(handle)
    spec_doc = docs_cache.get(handle_key)
    if spec_doc is None:
        try:
            spec_doc = json.loads(handle.to_json())
        except Exception:
            spec_doc = {}
        docs_cache[handle_key] = spec_doc

    ax_cache = figure_spec_cache.setdefault("ax_series", {})
    ax_key = (handle_key, int(ax_id))
    series_entries = ax_cache.get(ax_key)
    if series_entries is None:
        ax_spec = _find_axes_spec_by_id(spec_doc, int(ax_id))
        custom_cmaps = (
            spec_doc.get("custom_colormaps") if isinstance(spec_doc, Mapping) else None
        )
        series_entries = []
        if isinstance(ax_spec, Mapping):
            for ser in ax_spec.get("series", ()):
                ent = _series_variant_to_entry(ser, custom_cmaps=custom_cmaps)
                if ent is not None:
                    series_entries.append(ent)
        ax_cache[ax_key] = series_entries

    if not series_entries:
        return {}

    used_series = figure_spec_cache.setdefault("used_series", set())
    h_kind = getattr(h, "kind", None)
    h_lbl = getattr(h, "label", None)
    if h_lbl is not None:
        h_lbl = str(h_lbl)
        if not h_lbl or h_lbl.startswith("_"):
            h_lbl = None

    chosen_idx: int | None = None
    if h_lbl is not None:
        # First pass: unused series with exact (label, kind) match
        for idx, ent in enumerate(series_entries):
            if (
                (ax_key, idx) not in used_series
                and ent.get("label") == h_lbl
                and (h_kind is None or ent.get("kind") == h_kind)
            ):
                chosen_idx = idx
                break
        # Second pass: unused series with matching label
        if chosen_idx is None:
            for idx, ent in enumerate(series_entries):
                if (ax_key, idx) not in used_series and ent.get("label") == h_lbl:
                    chosen_idx = idx
                    break
        # Third pass: any series with matching label (even if previously used)
        if chosen_idx is None:
            for idx, ent in enumerate(series_entries):
                if ent.get("label") == h_lbl:
                    chosen_idx = idx
                    break
    else:
        # Unlabeled handle: match next unused series of same kind (e.g. fill_between / line / bar)
        for idx, ent in enumerate(series_entries):
            if (ax_key, idx) not in used_series and (
                h_kind is None or ent.get("kind") == h_kind
            ):
                chosen_idx = idx
                break
        if chosen_idx is None:
            for idx, ent in enumerate(series_entries):
                if (ax_key, idx) not in used_series:
                    chosen_idx = idx
                    break

    if chosen_idx is None:
        return {}

    used_series.add((ax_key, chosen_idx))
    resolved = dict(series_entries[chosen_idx])
    by_handle[hid] = resolved
    return dict(resolved)


def _extract_axes_last_series_entry(
    ax: Any,
    figure_spec_cache: dict[str, Any] | None = None,
) -> dict[str, Any]:
    cache = figure_spec_cache if figure_spec_cache is not None else {}
    handle = getattr(ax, "_handle", None)
    ax_id = getattr(ax, "_id", None)
    if handle is None or ax_id is None:
        return {"kind": "line"}
    docs_cache = cache.setdefault("docs", {})
    hkey = id(handle)
    spec_doc = docs_cache.get(hkey)
    if spec_doc is None:
        try:
            spec_doc = json.loads(handle.to_json())
        except Exception:
            spec_doc = {}
        docs_cache[hkey] = spec_doc
    ax_spec = _find_axes_spec_by_id(spec_doc, int(ax_id))
    if isinstance(ax_spec, Mapping):
        series_list = ax_spec.get("series") or []
        custom_cmaps = (
            spec_doc.get("custom_colormaps") if isinstance(spec_doc, Mapping) else None
        )
        for ser in reversed(series_list):
            ent = _series_variant_to_entry(ser, custom_cmaps=custom_cmaps)
            if ent is not None:
                return ent
    return {"kind": "line"}


def _is_artist_handle_obj(obj: Any) -> bool:
    return type(obj).__name__ == "_ArtistHandle" and hasattr(obj, "_ax")


class _LegendEntriesList(list):
    """`list` subclass carrying optional centered multi-row metadata for `Figure._emit_legend_from_kw`."""

    def __init__(
        self,
        items: Iterable[dict[str, Any]] = (),
        *,
        auto_center: bool = False,
        multi_row_ncols: int | None = None,
    ) -> None:
        super().__init__(items)
        self._auto_center = bool(auto_center)
        self._multi_row_ncols = (
            int(multi_row_ncols) if multi_row_ncols is not None else None
        )


def _unwrap_single_handle(item: Any) -> Any:
    while isinstance(item, list) and len(item) == 1:
        item = item[0]
    return item


def _flatten_legend_handles(
    handles: Sequence[Any],
) -> tuple[list[Any], bool, int | None]:
    """Flatten nested lists / `_ArtistList`s into handles while preserving composite `tuple`s.

    Returns `(flat_handles, had_multi_row_sublists, max_row_len)`.
    """
    out: list[Any] = []
    had_multi_sublist = False
    max_row_len: int | None = None

    def _visit(item: Any) -> None:
        nonlocal had_multi_sublist
        if item is None or isinstance(item, np.ndarray):
            return
        if isinstance(item, list):
            if len(item) > 1:
                had_multi_sublist = True
            for sub in item:
                _visit(sub)
            return
        if isinstance(item, tuple):
            # A hist() return tuple `(counts_ndarray, bins_ndarray, patches)` contains ndarrays;
            # extract its non-ndarray artist elements rather than treating it as a composite swatch.
            if any(isinstance(sub, np.ndarray) for sub in item):
                for sub in item:
                    if not isinstance(sub, np.ndarray):
                        _visit(sub)
                return
            out.append(item)
            return
        out.append(item)

    if isinstance(handles, tuple) and any(
        isinstance(sub, np.ndarray) for sub in handles
    ):
        _visit(handles)
    else:
        row_lens: list[int] = []
        for item in handles:
            before = len(out)
            _visit(item)
            added = len(out) - before
            if added > 0:
                row_lens.append(added)
        if had_multi_sublist and len(row_lens) >= 2:
            max_row_len = max(row_lens)
    return out, had_multi_sublist, max_row_len


def _handle_to_entry_dict(
    h: Any,
    *,
    figure_spec_cache: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Convert any artist handle, tuple of handles, Mappable, Axes, or LegendEntry to a Rust entry dict."""
    cache = figure_spec_cache if figure_spec_cache is not None else {}
    h = _unwrap_single_handle(h)

    if isinstance(h, tuple):
        flat_subs: list[Any] = []
        for sub in h:
            if sub is None or isinstance(sub, np.ndarray):
                continue
            if isinstance(sub, list):
                for inner in sub:
                    if inner is not None and not isinstance(inner, np.ndarray):
                        flat_subs.append(inner)
            else:
                flat_subs.append(sub)
        sub_entries = [
            _handle_to_entry_dict(sub, figure_spec_cache=cache) for sub in flat_subs
        ]
        if not sub_entries:
            return {"kind": "line"}
        primary = dict(sub_entries[0])
        if not primary.get("label"):
            for sub_d in sub_entries[1:]:
                if sub_d.get("label"):
                    primary["label"] = sub_d["label"]
                    break
        primary["kind"] = "tuple"
        primary["swatches"] = sub_entries
        primary["tuple_entries"] = sub_entries
        return primary

    if hasattr(h, "to_dict") and callable(h.to_dict):
        return dict(h.to_dict())
    if isinstance(h, Mapping):
        return dict(h)
    if type(h).__name__ == "Mappable" or (
        hasattr(h, "colormap") and hasattr(h, "vmin") and hasattr(h, "vmax")
    ):
        col = _extract_mappable_color(getattr(h, "colormap", None))
        d: dict[str, Any] = {"color": col, "kind": "patch"}
        lbl = getattr(h, "label", None)
        if lbl is not None and str(lbl) and not str(lbl).startswith("_"):
            d["label"] = str(lbl)
        return d
    if hasattr(h, "_handle") and hasattr(h, "_id") and hasattr(h, "plot"):
        return _extract_axes_last_series_entry(h, figure_spec_cache=cache)

    d = {}
    is_mp_artist = _is_artist_handle_obj(h)
    spec_fallback: dict[str, Any] = {}
    if is_mp_artist:
        spec_fallback = _resolve_artist_handle_from_spec(h, cache)

    kind_val = getattr(h, "kind", None)
    if isinstance(kind_val, str):
        d["kind"] = kind_val
    elif "kind" in spec_fallback:
        d["kind"] = spec_fallback["kind"]

    # Prefer explicit h.color; for Plotato _ArtistHandle with color=None, recover the real
    # Rust cycle color from FigureSpec BEFORE falling back to get_color() (which defaults to C0).
    col = _coerce_handle_color(getattr(h, "color", None))
    if col is None and "color" in spec_fallback:
        col = spec_fallback["color"]
    if (
        col is None
        and not is_mp_artist
        and hasattr(h, "get_color")
        and callable(h.get_color)
    ):
        col = _coerce_handle_color(h.get_color())
    if (
        col is None
        and not is_mp_artist
        and hasattr(h, "get_facecolor")
        and callable(h.get_facecolor)
    ):
        col = _coerce_handle_color(h.get_facecolor())
        d.setdefault("kind", "patch")
    if (
        col is None
        and is_mp_artist
        and hasattr(h, "get_color")
        and callable(h.get_color)
    ):
        col = _coerce_handle_color(h.get_color())
    if col is not None:
        d["color"] = col

    ec = _coerce_handle_color(getattr(h, "edgecolor", None))
    if ec is None and "edgecolor" in spec_fallback:
        ec = spec_fallback["edgecolor"]
    if ec is None and hasattr(h, "get_edgecolor") and callable(h.get_edgecolor):
        ec = _coerce_handle_color(h.get_edgecolor())
    if ec is not None:
        d["edgecolor"] = ec

    ls = getattr(h, "linestyle", None)
    if ls is None and "linestyle" in spec_fallback:
        ls = spec_fallback["linestyle"]
    if ls is None and hasattr(h, "get_linestyle") and callable(h.get_linestyle):
        ls = h.get_linestyle()
    if isinstance(ls, str) and ls.lower() != "none":
        d["linestyle"] = ls

    lw = getattr(h, "linewidth", None)
    if lw is None and "linewidth" in spec_fallback:
        lw = spec_fallback["linewidth"]
    if lw is None and hasattr(h, "get_linewidth") and callable(h.get_linewidth):
        lw = h.get_linewidth()
    if isinstance(lw, (int, float, np.number)):
        d["linewidth"] = float(lw)

    mk = getattr(h, "marker", None)
    if mk is None and "marker" in spec_fallback:
        mk = spec_fallback["marker"]
    if mk is None and hasattr(h, "get_marker") and callable(h.get_marker):
        mk = h.get_marker()
    if isinstance(mk, str) and mk.lower() != "none":
        d["marker"] = mk

    ms = getattr(h, "markersize", None)
    if ms is None and "markersize" in spec_fallback:
        ms = spec_fallback["markersize"]
    if ms is None and hasattr(h, "get_markersize") and callable(h.get_markersize):
        ms = h.get_markersize()
    if isinstance(ms, (int, float, np.number)):
        d["markersize"] = float(ms)

    ht = getattr(h, "hatch", None)
    if ht is None and "hatch" in spec_fallback:
        ht = spec_fallback["hatch"]
    if ht is None and hasattr(h, "get_hatch") and callable(h.get_hatch):
        ht = h.get_hatch()
    if isinstance(ht, str) and ht:
        d["hatch"] = ht

    al = getattr(h, "alpha", None)
    if al is None and "alpha" in spec_fallback:
        al = spec_fallback["alpha"]
    if al is None and hasattr(h, "get_alpha") and callable(h.get_alpha):
        al = h.get_alpha()
    if isinstance(al, (int, float, np.number)):
        d["alpha"] = float(al)

    lbl = getattr(h, "label", None)
    if (
        lbl is None or not str(lbl) or str(lbl).startswith("_")
    ) and "label" in spec_fallback:
        lbl = spec_fallback["label"]
    if (
        (lbl is None or not str(lbl) or str(lbl).startswith("_"))
        and hasattr(h, "get_label")
        and callable(h.get_label)
    ):
        lbl = h.get_label()
    if lbl is not None and str(lbl) and not str(lbl).startswith("_"):
        d["label"] = str(lbl)

    if "kind" not in d and "marker" in d and "linestyle" not in d:
        d["kind"] = "marker"
    return d


def _build_legend_entries(
    handles: Sequence[Any] | None = None,
    labels: Sequence[Any] | None = None,
) -> list[dict[str, Any]] | None:
    """Build Rust-compatible legend entry dicts from handles and/or labels without leaking object reprs."""
    if handles is None and labels is None:
        return None
    cache: dict[str, Any] = {}
    entries: list[dict[str, Any]] = []
    auto_center = False
    multi_row_ncols: int | None = None

    if handles is not None and labels is not None:
        raw_handles = (
            list(handles)
            if not isinstance(handles, tuple)
            or not any(isinstance(sub, np.ndarray) for sub in handles)
            else _flatten_legend_handles(handles)[0]
        )
        raw_labels = list(labels)
        if len(raw_handles) == len(raw_labels):
            paired_handles = [_unwrap_single_handle(h) for h in raw_handles]
        else:
            paired_handles, had_multi, max_row = _flatten_legend_handles(raw_handles)
            if had_multi and max_row is not None:
                auto_center = True
                multi_row_ncols = max_row
        for idx, (h, lbl) in enumerate(zip(paired_handles, raw_labels)):
            if h is None or isinstance(h, np.ndarray):
                continue
            d = _handle_to_entry_dict(h, figure_spec_cache=cache)
            if lbl is not None:
                d["label"] = str(lbl)
            elif not d.get("label"):
                d["label"] = f"Series {idx + 1}"
            entries.append(d)
    elif handles is not None:
        flat_handles, had_multi, max_row = _flatten_legend_handles(handles)
        if had_multi and max_row is not None:
            auto_center = True
            multi_row_ncols = max_row
        for idx, h in enumerate(flat_handles):
            d = _handle_to_entry_dict(h, figure_spec_cache=cache)
            if not d.get("label"):
                if isinstance(h, (str, int, float, np.number)) and not isinstance(
                    h, bool
                ):
                    d["label"] = str(h)
                else:
                    d["label"] = f"Series {idx + 1}"
            entries.append(d)
    elif labels is not None:
        for idx, lbl in enumerate(labels):
            if lbl is None or isinstance(lbl, np.ndarray):
                continue
            if hasattr(lbl, "to_dict") and callable(lbl.to_dict):
                entries.append(dict(lbl.to_dict()))
            elif isinstance(lbl, Mapping):
                entries.append(dict(lbl))
            elif isinstance(lbl, (str, int, float, np.number)) and not isinstance(
                lbl, bool
            ):
                entries.append({"label": str(lbl)})
            else:
                # Defensive: if an artist handle or list was accidentally passed in `labels`,
                # extract its entry cleanly instead of str(lbl) repr.
                for sub_h in _flatten_legend_handles([lbl])[0]:
                    d = _handle_to_entry_dict(sub_h, figure_spec_cache=cache)
                    if not d.get("label"):
                        d["label"] = f"Series {idx + 1}"
                    entries.append(d)
    if auto_center:
        return _LegendEntriesList(
            entries,
            auto_center=True,
            multi_row_ncols=multi_row_ncols,
        )
    return entries


__all__ = [
    "LegendEntry",
    "entrylegend",
    "catlegend",
    "numlegend",
    "sizelegend",
    "geolegend",
]
