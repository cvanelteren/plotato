"""UltraPlot-style global runtime configuration (`rc`) for MegaPlot."""

from __future__ import annotations

import ast
import os
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

_DEFAULT_RC: dict[str, Any] = {
    # Core theme, figure & layout (exact MegaPlot shipped defaults preserved)
    "theme": "ultraplot",
    "dpi": 150.0,
    "figure.facecolor": "#FFFFFF",
    "figure.edgecolor": "#FFFFFF",
    "figure.autolayout": False,
    "figure.margin": 0.05,
    "figure.titlesize": 10.8,
    "figure.titleweight": "bold",
    "refwidth": 2.7,
    "subplots.innerpad": 1.0,
    "subplots.outerpad": 0.5,
    "subplots.panelpad": 0.5,
    "subplots.panelwidth": 0.5,
    "subplots.wspace": None,
    "subplots.hspace": None,
    "subplots.share": "auto",
    "subplots.span": True,
    "subplots.tight": True,
    # Fonts & text
    "font.family": "TeX Gyre Heros",
    "font.sans-serif": ["TeX Gyre Heros", "DejaVu Sans", "Helvetica", "Arial", "sans-serif"],
    "font.serif": ["DejaVu Serif", "Times New Roman", "serif"],
    "font.monospace": ["DejaVu Sans Mono", "Courier New", "monospace"],
    "font.size": 9.0,
    "font.weight": "normal",
    "font.name": "TeX Gyre Heros",
    # Titles & suptitles
    "title.size": 10.0,
    "title.pad": 5.0,
    "title.weight": "normal",
    "title.color": "#000000",
    "title.loc": "center",
    "title.bbox": False,
    "title.border": True,
    "title.borderwidth": 1.5,
    "suptitle.size": 10.8,
    "suptitle.pad": 5.0,
    "suptitle.weight": "bold",
    "suptitle.color": "#000000",
    # Axis labels
    "label.size": 9.0,
    "label.pad": 4.0,
    "label.weight": "normal",
    "label.color": "#000000",
    # Subplot a-b-c labels
    "abc": False,
    "abcloc": "l",
    "abc.size": 10.0,
    "abc.weight": "bold",
    "abc.color": "#000000",
    "abc.border": True,
    "abc.borderwidth": 1.5,
    "abc.bbox": False,
    "abc.titlepad": 4.0,
    # Axes & spines
    "facecolor": "#FFFFFF",
    "axes.edgecolor": "#000000",
    "axes.linewidth": 0.6,
    "axes.xmargin": 0.05,
    "axes.ymargin": 0.05,
    "axes.autolimit_mode": "data",
    "axes.axisbelow": True,
    "axes.spines.top": True,
    "axes.spines.right": True,
    "axes.spines.bottom": True,
    "axes.spines.left": True,
    "axes.formatter.use_mathtext": False,
    "axes.formatter.limits": [-5, 6],
    # Major & minor grid
    "grid": True,
    "grid.which": "major",
    "grid.color": "#000000",
    "grid.alpha": 0.10,
    "grid.linewidth": 0.6,
    "grid.linestyle": "-",
    "gridminor": False,
    "gridminor.color": "#000000",
    "gridminor.alpha": 0.05,
    "gridminor.linewidth": 0.3,
    "gridminor.linestyle": "-",
    # Unified ticks & per-axis ticks
    "tick.labelsize": 8.6,
    "tick.labelcolor": "#000000",
    "tick.color": "#000000",
    "tick.dir": "out",
    "tick.len": 4.0,
    "tick.lenratio": 0.5,
    "tick.linewidth": 0.6,
    "tick.pad": 2.0,
    "tick.minor": True,
    "xtick.labelsize": 8.6,
    "xtick.color": "#000000",
    "xtick.direction": "out",
    "xtick.major.size": 4.0,
    "xtick.minor.size": 2.0,
    "xtick.major.width": 0.6,
    "xtick.minor.width": 0.48,
    "xtick.major.pad": 2.0,
    "xtick.minor.visible": True,
    "xtick.top": False,
    "xtick.bottom": True,
    "ytick.labelsize": 8.6,
    "ytick.color": "#000000",
    "ytick.direction": "out",
    "ytick.major.size": 4.0,
    "ytick.minor.size": 2.0,
    "ytick.major.width": 0.6,
    "ytick.minor.width": 0.48,
    "ytick.major.pad": 2.0,
    "ytick.minor.visible": True,
    "ytick.left": True,
    "ytick.right": False,
    # Lines, markers, patches & hatching
    "linewidth": 1.5,
    "lines.linestyle": "-",
    "lines.marker": "None",
    "lines.markersize": 4.2,
    "lines.markeredgewidth": 1.0,
    "lines.solid_capstyle": "round",
    "patch.linewidth": 0.6,
    "patch.edgecolor": "#000000",
    "patch.facecolor": "C0",
    "hatch.color": "#000000",
    "hatch.linewidth": 0.6,
    # Legend
    "legend.frameon": True,
    "legend.framealpha": 0.8,
    "legend.edgecolor": "#000000",
    "legend.facecolor": "#FFFFFF",
    "legend.fontsize": 8.6,
    "legend.title_fontsize": 9.0,
    "legend.loc": "best",
    "legend.borderpad": 0.4,
    "legend.handlelength": 1.6,
    # Colorbar
    "colorbar.width": 0.2,
    "colorbar.length": 1.0,
    "colorbar.pad": 1.22,
    "colorbar.insetpad": 0.7,
    "colorbar.extend": 1.3,
    "colorbar.frameon": True,
    "colorbar.framealpha": 0.8,
    "colorbar.grid": False,
    "colorbar.loc": "r",
    # Colormaps & cycles
    "cmap": "Fire",
    "cmap.diverging": "BuRd",
    "cmap.cyclic": "twilight",
    "cmap.qualitative": "colorblind10",
    "cmap.discrete": None,
    "cmap.lut": 256,
    "cycle": "colorblind",
    # Formatter & locator defaults
    "formatter.zerotrim": True,
    "formatter.limits": [-5, 6],
    "formatter.precision": None,
    "formatter.timerotation": "vertical",
    "locator.nbins": 7,
    # Geographic features & gridlines
    "geo.extent": "globe",
    "geo.round": True,
    "geo.lon0": 0.0,
    "geo.lat0": 0.0,
    "coast": False,
    "coast.color": "#000000",
    "coast.linewidth": 0.6,
    "borders": False,
    "borders.color": "#000000",
    "borders.linewidth": 0.5,
    "rivers": False,
    "rivers.color": "#1f77b4",
    "rivers.linewidth": 0.5,
    "land": False,
    "land.color": "#eae4d8",
    "ocean": False,
    "ocean.color": "#cfe5f5",
    "lakes": False,
    "lakes.color": "#cfe5f5",
    "grid.lonstep": 30.0,
    "grid.latstep": 30.0,
    "grid.labels": False,
    "grid.dms": False,
}

_RC_ALIASES: dict[str, str] = {
    "fontsize": "font.size",
    "font_size": "font.size",
    "text.fontsize": "font.size",
    "fontname": "font.family",
    "font.name": "font.family",
    "abc.loc": "abcloc",
    "abc_loc": "abcloc",
    "axes.grid": "grid",
    "axes.gridminor": "gridminor",
    "axes.grid.which": "grid.which",
    "axes.facecolor": "facecolor",
    "axes.cycle": "cycle",
    "axes.prop_cycle": "cycle",
    "axes.titlesize": "title.size",
    "axes.titlepad": "title.pad",
    "axes.titleweight": "title.weight",
    "axes.titlecolor": "title.color",
    "axes.labelsize": "label.size",
    "axes.labelpad": "label.pad",
    "axes.labelweight": "label.weight",
    "axes.labelcolor": "label.color",
    "axes.linewidth": "axes.linewidth",
    "axes.edgecolor": "axes.edgecolor",
    "cmap.sequential": "cmap",
    "colormap": "cmap",
    "figure.dpi": "dpi",
    "figure.theme": "theme",
    "figure.suptitle.size": "suptitle.size",
    "lines.linewidth": "linewidth",
    "lines.lw": "linewidth",
    "lw": "linewidth",
    "linestyle": "lines.linestyle",
    "ls": "lines.linestyle",
    "marker": "lines.marker",
    "markersize": "lines.markersize",
    "ms": "lines.markersize",
    "subplots.refwidth": "refwidth",
    "ref_width_in": "refwidth",
    "innerpad": "subplots.innerpad",
    "outerpad": "subplots.outerpad",
    "panelpad": "subplots.panelpad",
    "panelwidth": "subplots.panelwidth",
    "wspace": "subplots.wspace",
    "hspace": "subplots.hspace",
    "share": "subplots.share",
    "span": "subplots.span",
    "tight": "subplots.tight",
    "xmargin": "axes.xmargin",
    "ymargin": "axes.ymargin",
    "zerotrim": "formatter.zerotrim",
    "tick.direction": "tick.dir",
    "tick.length": "tick.len",
    "tick.size": "tick.len",
    "tick.minor.visible": "tick.minor",
    "xtick.major.direction": "xtick.direction",
    "ytick.major.direction": "ytick.direction",
    "grid.minor": "gridminor",
    "grid.minor.color": "gridminor.color",
    "grid.minor.alpha": "gridminor.alpha",
    "grid.minor.linewidth": "gridminor.linewidth",
    "grid.minor.linestyle": "gridminor.linestyle",
    "colorbar.inset.pad": "colorbar.insetpad",
    "colorbar.pad_em": "colorbar.pad",
    "land.facecolor": "land.color",
    "ocean.facecolor": "ocean.color",
    "coast.edgecolor": "coast.color",
    "borders.edgecolor": "borders.color",
    "rivers.edgecolor": "rivers.color",
}

# Propagate unified `tick.*` writes to `xtick.*` and `ytick.*`.
_TICK_PROPAGATION: dict[str, tuple[str, ...]] = {
    "tick.labelsize": ("xtick.labelsize", "ytick.labelsize"),
    "tick.color": ("xtick.color", "ytick.color"),
    "tick.dir": ("xtick.direction", "ytick.direction"),
    "tick.len": ("xtick.major.size", "ytick.major.size"),
    "tick.linewidth": ("xtick.major.width", "ytick.major.width"),
    "tick.pad": ("xtick.major.pad", "ytick.major.pad"),
    "tick.minor": ("xtick.minor.visible", "ytick.minor.visible"),
}

_MISSING = object()


def _canonical_key(key: str) -> str:
    if not isinstance(key, str):
        return key
    stripped = key.strip()
    return _RC_ALIASES.get(stripped.lower(), stripped)


def _parse_rc_scalar(raw: str) -> Any:
    """Safely parse a YAML-like scalar or inline list value from an `ultraplotrc` file."""
    text = raw.strip()
    if text == "" or text.lower() in ("null", "none", "~"):
        return None
    low = text.lower()
    if low == "true":
        return True
    if low == "false":
        return False
    # Strip inline trailing comments outside quotes
    if not (text.startswith(("'", '"', "[")) and text.endswith(("'", '"', "]"))):
        if " #" in text:
            text = text.split(" #", 1)[0].strip()
    try:
        return ast.literal_eval(text)
    except Exception:
        pass
    if text.startswith("[") and text.endswith("]"):
        inner = text[1:-1].strip()
        if not inner:
            return []
        return [_parse_rc_scalar(part) for part in inner.split(",")]
    return text


def _format_rc_value(val: Any) -> str:
    if val is None:
        return "null"
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, (int, float)):
        return repr(val)
    if isinstance(val, (list, tuple)):
        return "[" + ", ".join(_format_rc_value(v) for v in val) + "]"
    s = str(val)
    if s == "" or any(ch in s for ch in (":", "#", "[", "]")) or s.lower() in ("true", "false", "null", "none"):
        return repr(s)
    return s


class _RcContext:
    """Context manager returned by `rc.context(...)` that restores prior `rc` state on exit."""

    def __init__(self, configurator: RcConfigurator, updates: dict[str, Any]) -> None:
        self._rc = configurator
        self._updates = updates
        self._saved_values: dict[str, Any] = {}
        self._saved_explicit: set[str] = set()
        self._ctx_dict: dict[str, Any] = {}

    def __enter__(self) -> RcConfigurator:
        self._saved_values = dict.copy(self._rc)
        self._saved_explicit = set(self._rc._explicit)
        self._ctx_dict = {}
        self._rc._context_stack.append(self._ctx_dict)
        for key, value in self._updates.items():
            self._rc[key] = value
            self._ctx_dict[_canonical_key(key)] = value
        return self._rc

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._rc._context_stack and self._rc._context_stack[-1] is self._ctx_dict:
            self._rc._context_stack.pop()
        dict.clear(self._rc)
        dict.update(self._rc, self._saved_values)
        self._rc._explicit = self._saved_explicit


class RcConfigurator(dict[str, Any]):
    """Dict-like global configuration store with dot access, `context(...)`, `fill(...)`, and `reset()`."""

    def __init__(self, defaults: Mapping[str, Any] | None = None) -> None:
        initial = dict(_DEFAULT_RC) if defaults is None else dict(defaults)
        super().__init__(initial)
        object.__setattr__(self, "_explicit", set())
        object.__setattr__(self, "_context_stack", [])

    @property
    def defaults(self) -> dict[str, Any]:
        """Return a shallow copy of the built-in UltraPlot default `rc` values."""
        return dict(_DEFAULT_RC)

    @property
    def changed(self) -> dict[str, Any]:
        """Return a dict of settings whose values currently differ from built-in defaults."""
        diff: dict[str, Any] = {}
        for k, v in self.items():
            if k not in _DEFAULT_RC or v != _DEFAULT_RC[k]:
                diff[k] = v
        return diff

    def is_explicit(self, key: str) -> bool:
        """Return True if `key` was explicitly modified by the user or an active `rc.context`."""
        return _canonical_key(key) in self._explicit

    def __getitem__(self, key: str) -> Any:
        return super().__getitem__(_canonical_key(key))

    def __setitem__(self, key: str, value: Any) -> None:
        canon = _canonical_key(key)
        super().__setitem__(canon, value)
        self._explicit.add(canon)
        if canon in _TICK_PROPAGATION:
            for sub in _TICK_PROPAGATION[canon]:
                super().__setitem__(sub, value)
                self._explicit.add(sub)
        if self._context_stack:
            self._context_stack[-1][canon] = value
            if canon in _TICK_PROPAGATION:
                for sub in _TICK_PROPAGATION[canon]:
                    self._context_stack[-1][sub] = value

    def __delitem__(self, key: str) -> None:
        canon = _canonical_key(key)
        super().__delitem__(canon)
        self._explicit.discard(canon)

    def __contains__(self, key: object) -> bool:
        if isinstance(key, str):
            return super().__contains__(_canonical_key(key))
        return super().__contains__(key)

    def __getattr__(self, attr: str) -> Any:
        if attr.startswith("_"):
            raise AttributeError(attr)
        canon = _canonical_key(attr)
        if super().__contains__(canon):
            return super().__getitem__(canon)
        raise AttributeError(f"{type(self).__name__!r} object has no attribute or rc key {attr!r}")

    def __setattr__(self, attr: str, value: Any) -> None:
        if attr.startswith("_") or attr in type(self).__dict__:
            object.__setattr__(self, attr, value)
        else:
            self[attr] = value

    def get(self, key: str, default: Any = None) -> Any:
        canon = _canonical_key(key)
        return super().get(canon, default)

    def pop(self, key: str, default: Any = _MISSING) -> Any:
        canon = _canonical_key(key)
        self._explicit.discard(canon)
        if default is _MISSING:
            return super().pop(canon)
        return super().pop(canon, default)

    def setdefault(self, key: str, default: Any = None) -> Any:
        canon = _canonical_key(key)
        if canon not in self:
            self[canon] = default
        return self[canon]

    def update(self, *args: Any, **kwargs: Any) -> None:
        if len(args) > 1:
            raise TypeError(f"update expected at most 1 positional argument, got {len(args)}")
        if args:
            other = args[0]
            items = other.items() if isinstance(other, Mapping) else other
            for key, value in items:
                self[key] = value
        for key, value in kwargs.items():
            self[key] = value

    def find(self, key: str, context: bool = False) -> Any:
        """Return a single setting value, or `None` if absent (or not in active context when `context=True`)."""
        canon = _canonical_key(key)
        if context:
            for ctx_dict in reversed(self._context_stack):
                if canon in ctx_dict:
                    return ctx_dict[canon]
            return None
        return super().get(canon, None)

    def fill(self, props: Mapping[str, Any], context: bool = False) -> dict[str, Any]:
        """Resolve `{target_kwarg: rc_key}` mappings into a new dict of current rc values."""
        if not isinstance(props, Mapping):
            raise TypeError(f"fill expects a mapping of target keys to rc keys, got {type(props).__name__}")
        out: dict[str, Any] = {}
        for target_key, rc_key in props.items():
            if isinstance(rc_key, str):
                val = self.find(rc_key, context=context)
                if val is not None:
                    out[str(target_key)] = val
        return out

    def category(
        self,
        prefix: str,
        *,
        trimcat: bool = True,
        context: bool = False,
    ) -> dict[str, Any]:
        """Return settings beginning with `prefix + '.'` (with `prefix.` trimmed by default)."""
        cat = str(prefix).strip().rstrip(".")
        head = f"{cat}."
        out: dict[str, Any] = {}
        for k in self:
            if not isinstance(k, str) or not k.startswith(head):
                continue
            val = self.find(k, context=context)
            if val is None:
                continue
            out_key = k[len(head):] if trimcat else k
            out[out_key] = val
        return out

    def save(
        self,
        path: str | os.PathLike[str] | None = None,
        user: bool = True,
        comment: bool = True,
    ) -> Path:
        """Save current configuration to an `ultraplotrc` YAML-like `key: value` file."""
        target = Path("ultraplotrc") if path is None else Path(os.path.expanduser(os.fspath(path)))
        if target.is_dir():
            target = target / "ultraplotrc"
        target.parent.mkdir(parents=True, exist_ok=True)

        changed = self.changed if user else {}
        lines = ["# MegaPlot / UltraPlot runtime configuration\n"]
        if changed:
            lines.append("# Modified settings\n")
            for k in sorted(changed):
                lines.append(f"{k}: {_format_rc_value(changed[k])}\n")
            lines.append("\n")

        lines.append("# Default settings\n")
        for k in sorted(_DEFAULT_RC):
            if k in changed:
                continue
            prefix = "# " if comment else ""
            lines.append(f"{prefix}{k}: {_format_rc_value(_DEFAULT_RC[k])}\n")

        target.write_text("".join(lines), encoding="utf-8")
        return target

    def load(self, path: str | os.PathLike[str] | None = None) -> RcConfigurator:
        """Load settings from an `ultraplotrc` file safely (`key: value` lines)."""
        if path is not None:
            target = Path(os.path.expanduser(os.fspath(path)))
            if not target.is_file():
                raise FileNotFoundError(f"rc file not found: {target}")
        else:
            candidates = [
                Path("ultraplotrc"),
                Path.home() / ".ultraplot" / "ultraplotrc",
                Path.home() / ".ultraplotrc",
            ]
            target = next((p for p in candidates if p.is_file()), None)  # type: ignore[assignment]
            if target is None:
                return self

        text = target.read_text(encoding="utf-8")
        for raw_line in text.splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if ":" not in line:
                continue
            k_part, v_part = line.split(":", 1)
            key = k_part.strip()
            if not key:
                continue
            self[key] = _parse_rc_scalar(v_part)
        return self

    def reset(self) -> RcConfigurator:
        """Restore all `rc` settings to their built-in UltraPlot defaults."""
        dict.clear(self)
        dict.update(self, _DEFAULT_RC)
        self._explicit.clear()
        return self

    def context(self, *args: Any, **kwargs: Any) -> _RcContext:
        """Temporarily override `rc` settings inside a `with rc.context(...):` block.

        Accepts either a mapping positional argument, keyword arguments, or both.
        """
        if len(args) > 1:
            raise TypeError(f"context expected at most 1 positional argument, got {len(args)}")
        updates: dict[str, Any] = {}
        if args:
            other = args[0]
            items = other.items() if isinstance(other, Mapping) else other
            for key, value in items:
                updates[_canonical_key(key)] = value
        for key, value in kwargs.items():
            updates[_canonical_key(key)] = value
        return _RcContext(self, updates)

    def _is_modified(self, *keys: str) -> tuple[bool, Any]:
        for k in keys:
            canon = _canonical_key(k)
            if self.is_explicit(canon) or (canon in self and canon in _DEFAULT_RC and self[canon] != _DEFAULT_RC[canon]):
                return True, self[canon]
        return False, None

    def to_theme_override(self) -> dict[str, Any]:
        """Return a dict of explicitly modified theme-relevant keys for `FigureHandle.set_theme_override`."""
        from .colors import resolve_cmap_name, resolve_cycle_spec
        from .units import units

        out: dict[str, Any] = {}

        def _set_float(out_key: str, *rc_keys: str) -> None:
            mod, val = self._is_modified(*rc_keys)
            if mod and val is not None:
                out[out_key] = float(val)

        def _set_bool(out_key: str, *rc_keys: str) -> None:
            mod, val = self._is_modified(*rc_keys)
            if mod and val is not None:
                out[out_key] = bool(val)

        def _set_str(out_key: str, *rc_keys: str) -> None:
            mod, val = self._is_modified(*rc_keys)
            if mod and val is not None:
                out[out_key] = str(val)

        _set_float("font_size", "font.size")
        _set_float("title_size", "title.size")
        _set_float("label_size", "label.size")
        _set_float("tick_label_size", "tick.labelsize", "xtick.labelsize", "ytick.labelsize")
        _set_float("axes_linewidth", "axes.linewidth")
        _set_str("axes_edgecolor", "axes.edgecolor")
        _set_str("axes_facecolor", "facecolor")
        _set_str("figure_facecolor", "figure.facecolor")
        _set_str("grid_color", "grid.color")
        _set_float("grid_alpha", "grid.alpha")
        _set_float("grid_linewidth", "grid.linewidth")
        _set_float("grid_minor_alpha", "gridminor.alpha")
        _set_float("line_width", "linewidth")
        _set_float("tick_major_size", "tick.len", "xtick.major.size", "ytick.major.size")
        _set_bool("tick_minor_visible", "tick.minor", "xtick.minor.visible", "ytick.minor.visible")
        _set_str("tick_direction", "tick.dir", "xtick.direction", "ytick.direction")
        _set_bool("legend_frameon", "legend.frameon")
        _set_float("legend_font_size", "legend.fontsize")
        _set_float("colorbar_pad_em", "colorbar.pad")
        _set_bool("spines_top", "axes.spines.top")
        _set_bool("spines_right", "axes.spines.right")
        _set_bool("spines_bottom", "axes.spines.bottom")
        _set_bool("spines_left", "axes.spines.left")
        _set_bool("axes_grid", "grid")
        _set_bool("axes_grid_minor", "gridminor")

        mod_cb_w, val_cb_w = self._is_modified("colorbar.width")
        if mod_cb_w and val_cb_w is not None:
            out["colorbar_width_pt"] = float(
                units(val_cb_w, numeric="in", dest="pt", fontsize=float(self["font.size"]))
            )

        mod_ff, val_ff = self._is_modified("font.family")
        if mod_ff and val_ff is not None:
            if isinstance(val_ff, Sequence) and not isinstance(val_ff, (str, bytes)):
                out["font_family"] = str(val_ff[0]) if len(val_ff) > 0 else "sans-serif"
            else:
                out["font_family"] = str(val_ff)

        mod_cyc, val_cyc = self._is_modified("cycle")
        if mod_cyc and val_cyc is not None:
            out["cycle"] = resolve_cycle_spec(val_cyc)

        mod_cseq, val_cseq = self._is_modified("cmap")
        if mod_cseq and val_cseq is not None:
            out["cmap_sequential"] = resolve_cmap_name(val_cseq)

        mod_cdiv, val_cdiv = self._is_modified("cmap.diverging")
        if mod_cdiv and val_cdiv is not None:
            out["cmap_diverging"] = resolve_cmap_name(val_cdiv)

        return out

    def to_dict(self) -> dict[str, Any]:
        """Return a plain `dict` snapshot of the current configuration."""
        return dict(self)

    def __iter__(self) -> Iterator[str]:
        return super().__iter__()

    def __repr__(self) -> str:
        return f"rc({super().__repr__()})"


def load_ultraplotrc(path: str | os.PathLike[str] | None = None) -> RcConfigurator:
    """Explicitly load an `ultraplotrc` file into the global `rc` configurator."""
    return rc.load(path)


rc = RcConfigurator()

__all__ = ["rc", "RcConfigurator", "load_ultraplotrc"]
