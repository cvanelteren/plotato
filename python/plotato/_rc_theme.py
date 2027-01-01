"""Theme override serialization methods for RcConfigurator."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from typing import Any, TYPE_CHECKING

from ._rc_aliases import _FONT_SCALINGS


if TYPE_CHECKING:
    from ._typing_hosts import _RcConfiguratorMixinHost as _MixinBase
else:
    _MixinBase = object


class _RcConfiguratorThemeMixin(_MixinBase):
    """Mixin providing methods for ``RcConfigurator``."""

    def to_theme_override(self) -> dict[str, Any]:
        """Return a dict of explicitly modified theme-relevant keys for ``FigureHandle.set_theme_override``.

        Converts font sizes and colorbar widths into points, expands generic
        font families, and resolves cycle/colormap names into Rust theme fields.

        Returns
        -------
        dict[str, Any]
            Dictionary of modified theme override fields ready for the native
            Plotato engine.
        """
        cached = self._theme_override_cache
        if cached is not None:
            return dict(cached)

        from .colors import resolve_cmap_name, resolve_cycle_spec
        from .units import units

        out: dict[str, object] = {}

        base_fs = self.get("font.size", 9.0)
        base_fs_pt = (
            float(base_fs)
            if isinstance(base_fs, (int, float)) and not isinstance(base_fs, bool)
            else 9.0
        )

        def _coerce_pt(val: Any) -> float:
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                return float(val)
            if isinstance(val, str):
                low = val.strip().lower()
                if low in _FONT_SCALINGS:
                    return base_fs_pt * _FONT_SCALINGS[low]
                return float(units(val, numeric="pt", dest="pt", fontsize=base_fs_pt))
            return float(val)

        def _set_pt(out_key: str, *rc_keys: str) -> None:
            mod, val = self._is_modified(*rc_keys)
            if mod and val is not None:
                out[out_key] = _coerce_pt(val)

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

        _set_pt("font_size", "font.size")
        _set_pt("title_size", "title.size")
        _set_str("title_weight", "title.weight", "axes.titleweight")
        _set_str("title_color", "title.color", "axes.titlecolor")
        # Label / legend text ink: `label.color` (alias `axes.labelcolor`) wins over the
        # generic `text.color`; `text.color` also tints titles unless they are set directly.
        from .colors import _normalize_color_string

        def _norm_text_color(val: object) -> str | None:
            if val is None:
                return None
            if isinstance(val, str) and val.strip().lower() in ("none", ""):
                return None
            try:
                return _normalize_color_string(val)
            except ValueError:
                return None

        mod_lc, val_lc = self._is_modified("label.color", "axes.labelcolor")
        mod_tc, val_tc = self._is_modified("text.color")
        text_col = _norm_text_color(val_tc) if mod_tc else None
        label_col = _norm_text_color(val_lc) if mod_lc else None
        if label_col is not None:
            out["label_color"] = label_col
        elif text_col is not None:
            out["label_color"] = text_col
        if text_col is not None and "title_color" not in out:
            mod_title, _ = self._is_modified("title.color", "axes.titlecolor")
            if not mod_title:
                out["title_color"] = text_col
        _set_pt("label_size", "label.size")
        _set_pt("label_pad", "label.pad", "axes.labelpad")
        _set_pt("suptitle_size", "figure.titlesize", "suptitle.size")
        _set_str("suptitle_weight", "figure.titleweight", "suptitle.weight")
        _set_pt("suptitle_pad", "suptitle.pad")
        _set_str("suptitle_color", "suptitle.color")
        _set_pt("abc_size", "abc.size")
        _set_str("abc_weight", "abc.weight")
        _set_str("abc_color", "abc.color")
        _set_pt(
            "tick_label_size", "tick.labelsize", "xtick.labelsize", "ytick.labelsize"
        )
        _set_float("axes_linewidth", "axes.linewidth")
        _set_str("axes_edgecolor", "axes.edgecolor")
        _set_str("axes_facecolor", "facecolor")
        mod_fig_fc, val_fig_fc = self._is_modified("figure.facecolor")
        if mod_fig_fc and val_fig_fc is not None:
            if isinstance(val_fig_fc, str) and val_fig_fc.strip().startswith("#"):
                out["figure_facecolor"] = val_fig_fc
            else:
                from ._figure_helpers import _normalize_figure_facecolor

                norm_fig_fc = _normalize_figure_facecolor(val_fig_fc)
                if norm_fig_fc is not None:
                    out["figure_facecolor"] = norm_fig_fc
        _set_str("grid_color", "grid.color")
        _set_float("grid_alpha", "grid.alpha")
        _set_float("grid_linewidth", "grid.linewidth", "grid.width")
        _set_str(
            "grid_linestyle", "grid.linestyle", "grid.style", "grid.major.linestyle"
        )
        _set_float("grid_minor_alpha", "gridminor.alpha")
        _set_float("line_width", "linewidth")
        _set_float(
            "tick_major_size", "tick.len", "xtick.major.size", "ytick.major.size"
        )
        _set_float("tick_minor_size", "xtick.minor.size", "ytick.minor.size")
        _set_bool(
            "tick_minor_visible",
            "tick.minor",
            "xtick.minor.visible",
            "ytick.minor.visible",
        )
        _set_str("tick_direction", "tick.dir", "xtick.direction", "ytick.direction")
        _set_bool("legend_frameon", "legend.frameon")
        _set_pt("legend_font_size", "legend.fontsize")
        _set_float("legend_borderpad_em", "legend.borderpad")
        _set_float("legend_handlelength_em", "legend.handlelength")
        _set_float("legend_handletextpad_em", "legend.handletextpad")
        _set_float("legend_labelspacing_em", "legend.labelspacing")
        _set_float("legend_columnspacing_em", "legend.columnspacing")
        _set_float("colorbar_pad_em", "colorbar.pad")
        _set_bool("spines_top", "axes.spines.top")
        _set_bool("spines_right", "axes.spines.right")
        _set_bool("spines_bottom", "axes.spines.bottom")
        _set_bool("spines_left", "axes.spines.left")
        _set_bool("axes_grid", "grid")
        _set_bool("axes_grid_minor", "gridminor")

        mod_which, val_which = self._is_modified("grid.which")
        if mod_which and isinstance(val_which, str):
            w = val_which.strip().lower()
            if w == "both":
                out.setdefault("axes_grid", True)
                out.setdefault("axes_grid_minor", True)
            elif w == "minor":
                out.setdefault("axes_grid_minor", True)

        mod_cb_w, val_cb_w = self._is_modified("colorbar.width")
        if mod_cb_w and val_cb_w is not None:
            out["colorbar_width_pt"] = float(
                units(val_cb_w, numeric="in", dest="pt", fontsize=base_fs_pt)
            )

        mod_ff, val_ff = self._is_modified("font.family")
        mod_serif, _ = self._is_modified("font.serif")
        mod_sans, _ = self._is_modified("font.sans-serif")
        mod_mono, _ = self._is_modified("font.monospace")
        if (mod_ff or mod_serif or mod_sans or mod_mono) and self.get(
            "font.family"
        ) is not None:
            raw_ff = (
                val_ff if (mod_ff and val_ff is not None) else self.get("font.family")
            )
            if isinstance(raw_ff, Sequence) and not isinstance(raw_ff, (str, bytes)):
                tokens = [str(x).strip() for x in raw_ff if str(x).strip()]
            else:
                tokens = [t.strip() for t in str(raw_ff).split(",") if t.strip()]
            generic_map = {
                "serif": "font.serif",
                "sans-serif": "font.sans-serif",
                "sans": "font.sans-serif",
                "monospace": "font.monospace",
                "mono": "font.monospace",
            }
            expanded: list[str] = []
            seen: set[str] = set()

            def _push(name: str) -> None:
                n = name.strip().strip("'\"")
                if n and n.lower() not in seen:
                    seen.add(n.lower())
                    expanded.append(n)

            if tokens:
                first_rc_key = generic_map.get(tokens[0].lower())
                if first_rc_key is not None:
                    for tok in tokens:
                        rc_list_key = generic_map.get(tok.lower())
                        if rc_list_key is not None:
                            fam_list = self.get(rc_list_key)
                            if isinstance(fam_list, Sequence) and not isinstance(
                                fam_list, (str, bytes)
                            ):
                                for item in fam_list:
                                    _push(str(item))
                            elif isinstance(fam_list, str):
                                for item in fam_list.split(","):
                                    _push(item)
                            _push(tok)
                        else:
                            _push(tok)
                    if expanded:
                        out["font_family"] = ", ".join(expanded)
                elif mod_ff:
                    for tok in tokens:
                        _push(tok)
                    if expanded:
                        out["font_family"] = ", ".join(expanded)

        mod_cyc, val_cyc = self._is_modified("cycle")
        if mod_cyc and val_cyc is not None:
            out["cycle"] = resolve_cycle_spec(val_cyc)

        mod_cseq, val_cseq = self._is_modified("cmap")
        if mod_cseq and val_cseq is not None:
            out["cmap_sequential"] = resolve_cmap_name(val_cseq)

        mod_cdiv, val_cdiv = self._is_modified("cmap.diverging")
        if mod_cdiv and val_cdiv is not None:
            out["cmap_diverging"] = resolve_cmap_name(val_cdiv)

        object.__setattr__(self, "_theme_override_cache", dict(out))
        return out

    def to_dict(self) -> dict[str, object]:
        """Return a plain ``dict`` snapshot of the current configuration.

        Returns
        -------
        dict[str, Any]
            Shallow copy of all active rc key-value pairs.
        """
        return dict(self)

    def __iter__(self) -> Iterator[str]:
        return super().__iter__()

    def __repr__(self) -> str:
        return f"rc({super().__repr__()})"
