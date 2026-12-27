"""Axes formatting, limits, scales, ticks, labels, spines, and clearing methods for Plotato Axes."""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

from . import data as _mp_data
from ._axes_helpers import (
    _coerce_fontsize_pt,
    _coerce_geo_lines,
    _coerce_mpl_rotation_to_svg_deg,
    _coerce_single_color,
    _coerce_step_deg,
    _coerce_unit_pt,
    _color_obj_to_hex,
    _extract_formatter_spec,
    _extract_locator_spec,
    _find_axes_layout_entry,
    _normalize_hatch,
    _normalize_spine_loc_for_rust,
    _normalize_tick_loc_for_rust,
    _normalize_tick_side_for_rust,
    _parse_geo_label_sides,
    _parse_polar_rscale,
    _parse_polar_theta0,
    _parse_polar_thetadir,
    _parse_taylor_corr_ticks,
    _parse_taylor_quadrant,
    _resolve_geo_color_arg,
    _TextProxy,
    _TickLabelProxy,
    _unwrap_plotato_spec,
)
from ._typing import AxesExtraFormatKwargs, BasemapName, Unpack
from .colors import resolve_cycle_spec
from .rc import rc
from .units import units as _units

if TYPE_CHECKING:
    from .axes import Axes


class _AxesFormatMixin:
    """Axes formatting, limits, scales, ticks, labels, spines, and clearing methods for Plotato Axes."""

    def set_prop_cycle(self, cycle: Any, **kwargs: Any) -> Axes:
        """Set the axes color cycle from a cycle name, `Cycle`, or color sequence."""
        if cycle is None and "color" in kwargs:
            cycle = kwargs["color"]
        if cycle is None:
            return self
        return self.format(cycle=resolve_cycle_spec(cycle))

    def get_center_of_axes(self) -> tuple[float, float]:
        """Return the normalized center `(0.5, 0.5)` of the axes."""
        return (0.5, 0.5)

    def cla(self, *, _clear_figure_insets: bool = False) -> Axes:
        """Clear all series, patches, annotations, insets, panels, twins, and axes-level guides from this axes."""
        # Use Rust's authoritative descendant set so stale Python wrapper lists can never
        # touch a reused ID belonging to an unrelated sibling panel.
        fig = getattr(self, "_figure", None)
        pre_ids: set[int] = {int(self._id)}
        pre_ids.update(int(i) for i in self._handle.descendant_ids(self._id))

        self._datashade_layers.clear()
        keep_cmaps = (
            fig._collect_live_datashade_colormaps() if fig is not None else None
        )
        self._handle.clear_axes(
            self._id,
            keep_colormaps=keep_cmaps,
            clear_figure_insets=bool(_clear_figure_insets),
        )
        valid_ids = {int(i) for i in self._handle.all_axes_ids()}
        # Only IDs that were actually removed from Rust (preserving `bounds_in_figure`
        # overlays on normal `base.cla()`) plus `self._id` itself.
        removed_ids: set[int] = {int(self._id)} | (pre_ids - valid_ids)
        destroyed_child_ids: set[int] = pre_ids - valid_ids

        if fig is not None:
            from .legends import _forget_cleared_axes

            _forget_cleared_axes(fig, removed_ids)
            if hasattr(fig, "_datashade_axes"):
                for aid in removed_ids:
                    sub_ds = fig._datashade_axes.pop(aid, None)
                    if sub_ds is not None and hasattr(sub_ds, "_datashade_layers"):
                        sub_ds._datashade_layers.clear()
            if hasattr(fig, "_live_axes_wrappers"):
                for w_ax in list(fig._live_axes_wrappers):
                    w_id = int(getattr(w_ax, "_id", -1))
                    if w_id in removed_ids:
                        if hasattr(w_ax, "_datashade_layers"):
                            w_ax._datashade_layers.clear()
                        if hasattr(w_ax, "_custom_arrows"):
                            w_ax._custom_arrows.clear()
                        if hasattr(w_ax, "_fancy_arrows"):
                            w_ax._fancy_arrows.clear()
                        if hasattr(w_ax, "_transformed_patches"):
                            w_ax._transformed_patches.clear()
                        if hasattr(w_ax, "_blended_annotations"):
                            w_ax._blended_annotations.clear()
                        if w_id in destroyed_child_ids:
                            w_ax._deleted = True
                            fig._live_axes_wrappers.discard(w_ax)
            if hasattr(fig, "_added_axes") and destroyed_child_ids:
                fig._added_axes = [
                    a
                    for a in fig._added_axes
                    if int(getattr(a, "_id", -1)) not in destroyed_child_ids
                ]
            if (
                getattr(fig, "_figure_patch_axes", None) is not None
                and int(fig._figure_patch_axes._id) in destroyed_child_ids
            ):
                fig._figure_patch_axes = None
            if hasattr(fig, "_external_slots"):
                for rid in removed_ids:
                    fig._external_slots.pop(rid, None)
            if hasattr(fig, "_pending_1d_colorbars"):
                for k in [
                    k
                    for k in fig._pending_1d_colorbars
                    if k[0][0] == "axes" and k[0][1] in removed_ids
                ]:
                    slot = fig._pending_1d_colorbars.pop(k, None)
                    if slot is not None:
                        for p in slot.get("proxies", ()):
                            p._bind_id(None)
            if hasattr(fig, "_guide_queue"):
                for k in [
                    k
                    for k in fig._guide_queue
                    if k[1][0] == "axes" and k[1][1] in removed_ids
                ]:
                    slot = fig._guide_queue.pop(k, None)
                    if slot is not None:
                        for p in slot.get("proxies", ()):
                            p._bind_id(None)
                for qkey in list(fig._guide_queue.keys()):
                    slot = fig._guide_queue.get(qkey)
                    if not isinstance(slot, dict) or "auto_axes_ids" not in slot:
                        continue
                    old_ids = slot["auto_axes_ids"]
                    if not old_ids:
                        continue
                    kept_ids = [aid for aid in old_ids if aid not in removed_ids]
                    slot["auto_axes_ids"] = kept_ids
                    if not kept_ids:
                        slot["include_auto"] = False
                        if not slot.get("entries"):
                            popped = fig._guide_queue.pop(qkey, None)
                            if popped is not None:
                                for p in popped.get("proxies", ()):
                                    p._bind_id(None)

            for attr, rec_attr in (
                ("_custom_arrow_axes", "_custom_arrows"),
                ("_fancy_arrow_axes", "_fancy_arrows"),
                ("_blended_annotation_axes", "_blended_annotations"),
                ("_transformed_patch_axes", "_transformed_patches"),
            ):
                tracked = getattr(fig, attr, None)
                if isinstance(tracked, list):
                    kept: list[Any] = []
                    for a in tracked:
                        aid = int(getattr(a, "_id", -1))
                        if aid in removed_ids or aid not in valid_ids:
                            if hasattr(a, rec_attr):
                                getattr(a, rec_attr).clear()
                        else:
                            kept.append(a)
                    setattr(fig, attr, kept)

            self._handle.prune_datashade_colormaps(
                keep_colormaps=fig._collect_live_datashade_colormaps()
            )
        self._last_mappable = None
        self._insets = [
            ins for ins in self._insets if int(getattr(ins, "_id", -1)) in valid_ids
        ]
        self._data_insets = [
            (ins, box)
            for ins, box in self._data_insets
            if int(getattr(ins, "_id", -1)) in valid_ids
        ]
        for plist in self._panel_dict.values():
            plist.clear()
        for attr in ("_panels", "_twins", "_twin_axes", "_extra_twins"):
            lst = getattr(self, attr, None)
            if isinstance(lst, list):
                lst.clear()
        self._custom_arrows.clear()
        self._fancy_arrows.clear()
        self._blended_annotations.clear()
        self._transformed_patches.clear()
        self._scatter_pinned_xlim = None
        self._scatter_pinned_ylim = None
        self.lines.clear()
        self.collections.clear()
        self.patches.clear()
        self.texts.clear()
        self.containers.clear()
        self._labeled_handles.clear()
        self._last_legend_entries = None
        self._last_legend_ref = None
        fig_q = getattr(getattr(self, "_figure", None), "_guide_queue", None)
        if isinstance(fig_q, dict):
            for qk in list(fig_q):
                tk = qk[1] if isinstance(qk, tuple) and len(qk) == 3 else None
                if (
                    qk[0] == "legend"
                    and isinstance(tk, tuple)
                    and tk[:2] == ("axes", self._id)
                ):
                    fig_q.pop(qk, None)
        self._auto_inverted_x = False
        self._auto_inverted_y = False
        self._invert_x = False
        self._invert_y = False
        self._user_invert_x = False
        self._user_invert_y = False
        self._user_xlim = False
        self._user_ylim = False
        self._xlabel_visible = True
        self._ylabel_visible = True
        self._axis_on = True
        self._frame_on = True
        self._facecolor = None
        self._axisbelow = rc["axes.axisbelow"]
        self._pre_axis_off_state = None
        self._pre_frame_off_state = None
        rc_ab = self._axisbelow
        if isinstance(rc_ab, bool):
            ab_mode = "below" if rc_ab else "above"
        elif isinstance(rc_ab, str) and rc_ab.strip().lower() == "line":
            ab_mode = "line"
            self._axisbelow = "line"
        else:
            ab_mode = "below"
        if ab_mode != "below":
            try:
                self._handle.set_axes_axisbelow(self._id, ab_mode)
            except Exception:
                pass
        for _meta_k in (
            "title",
            "title_align",
            "axisbelow",
            "ltitle",
            "rtitle",
            "xlabel",
            "ylabel",
            "zlabel",
            "tlabel",
            "llabel",
            "rlabel",
            "titleloc",
            "titlepad",
            "xlabelpad",
            "ylabelpad",
            "suptitle",
            "figtitle",
            "abcpad",
            "xlim",
            "ylim",
            "xticks",
            "yticks",
            "xticklabels",
            "yticklabels",
            "xtickloc",
            "ytickloc",
            "xticklabelloc",
            "yticklabelloc",
            "xticklabelsize",
            "yticklabelsize",
            "xticklabelweight",
            "yticklabelweight",
        ):
            self._format_meta.pop(_meta_k, None)
        self._nested_container_hidden = False
        self._broken_axis_converted = False
        return self

    clear = cla

    @staticmethod
    def _coerce_tickwidth_pt(val: Any) -> float | None:
        if val is None:
            return None
        if isinstance(val, str):
            s = val.strip().lower()
            if s.endswith("em"):
                # Match UltraPlot's units(tickwidth) where em-widths convert via inches (em * font_size / 72)
                # so strings like '5em' yield crisp sub-point ticks (~0.625pt) rather than 45pt solid blocks.
                return float(
                    _units(
                        val,
                        numeric="in",
                        dest="in",
                        fontsize=float(rc["font.size"]),
                    )
                )
        return _coerce_unit_pt(val)

    @staticmethod
    def _resolve_scale_arg(sc: Any) -> Any:
        if sc is None:
            return None
        if isinstance(sc, tuple) and len(sc) >= 1 and isinstance(sc[0], str):
            try:
                from .scales import Scale as _resolve_scale

                return _unwrap_plotato_spec(_resolve_scale(*sc))
            except Exception:
                return str(sc[0])
        return _unwrap_plotato_spec(sc)

    @staticmethod
    def _is_datetime_scale_spec(sc: Any) -> bool:
        if isinstance(sc, str):
            return sc.strip().lower() in ("datetime", "date")
        if isinstance(sc, dict):
            return str(sc.get("kind", "")).strip().lower() in ("datetime", "date")
        return False

    def _format_record_extra_meta(
        self,
        *,
        titleabove: bool | None,
        abcpad: float | str | None,
        labelweight: str | None,
        inlinelabels: bool | None,
        lonticklen: float | str | None,
        latticklen: float | str | None,
        lonminorlocator: Any,
        latminorlocator: Any,
        lonformatter: Any,
        latformatter: Any,
        xminorlocator: Any,
        yminorlocator: Any,
        extra_format_kwargs: dict[str, Any],
    ) -> None:
        """Validate unit-bearing extra kwargs, record style aliases, and warn on unknown keys."""
        for pad_key in ("labelpad", "xlabelpad", "ylabelpad"):
            if (
                pad_key in extra_format_kwargs
                and extra_format_kwargs[pad_key] is not None
            ):
                self._format_meta[pad_key] = _coerce_unit_pt(
                    extra_format_kwargs[pad_key]
                )

        if titleabove is not None:
            self._format_meta["titleabove"] = bool(titleabove)
        if abcpad is not None:
            self._format_meta["abcpad"] = _coerce_unit_pt(abcpad)
        if labelweight is not None:
            self._format_meta["labelweight"] = str(labelweight)
        if inlinelabels is not None:
            self._format_meta["inlinelabels"] = bool(inlinelabels)
        if lonticklen is not None:
            self._format_meta["lonticklen"] = _coerce_unit_pt(lonticklen)
        if latticklen is not None:
            self._format_meta["latticklen"] = _coerce_unit_pt(latticklen)
        if lonminorlocator is not None:
            self._format_meta["lonminorlocator"] = lonminorlocator
        if latminorlocator is not None:
            self._format_meta["latminorlocator"] = latminorlocator
        if lonformatter is not None:
            self._format_meta["lonformatter"] = lonformatter
        if latformatter is not None:
            self._format_meta["latformatter"] = latformatter
        if xminorlocator is not None:
            self._format_meta["xminorlocator"] = xminorlocator
            self._minorlocator = xminorlocator
        if yminorlocator is not None:
            self._format_meta["yminorlocator"] = yminorlocator
            self._minorlocator = yminorlocator

        if extra_format_kwargs:
            from ._typing import AxesExtraFormatKwargs as _AxesExtraFormatKwargs

            known_extra = _AxesExtraFormatKwargs.__annotations__
            for ek, ev in extra_format_kwargs.items():
                if ek not in known_extra:
                    from .deprecations import warn_deprecated as _warn_deprecated

                    _warn_deprecated(
                        f"unknown Axes.format() keyword argument {ek!r}",
                        since="0.7",
                        remove_in="0.8",
                        stacklevel=3,
                    )
                self._format_meta[ek] = ev

    def _format_resolve_titles_and_abc(
        self,
        *,
        title: str | None,
        centertitle: str | None,
        title_align: str | None,
        titleloc: str | None,
        ltitle: str | None,
        lefttitle: str | None,
        rtitle: str | None,
        righttitle: str | None,
        ultitle: str | None,
        upperlefttitle: str | None,
        uctitle: str | None,
        uppercentertitle: str | None,
        urtitle: str | None,
        upperrighttitle: str | None,
        lltitle: str | None,
        lowerlefttitle: str | None,
        lctitle: str | None,
        lowercentertitle: str | None,
        lrtitle: str | None,
        lowerrighttitle: str | None,
        abc: bool | str | None,
        extra_format_kwargs: dict[str, Any],
    ) -> tuple[str | None, str | None, dict[str, str | None], str | None]:
        """Resolve title, title alignment/location, corner titles, and abc label spec."""
        eff_title: Any = (
            title
            if title is not None
            else (
                centertitle
                if centertitle is not None
                else extra_format_kwargs.get("ctitle")
            )
        )
        eff_title_align = title_align
        extra_titles: dict[str, str | None] = {
            "ltitle": ltitle if ltitle is not None else lefttitle,
            "rtitle": rtitle if rtitle is not None else righttitle,
            "ultitle": ultitle if ultitle is not None else upperlefttitle,
            "uctitle": uctitle if uctitle is not None else uppercentertitle,
            "urtitle": urtitle if urtitle is not None else upperrighttitle,
            "lltitle": lltitle if lltitle is not None else lowerlefttitle,
            "lctitle": lctitle if lctitle is not None else lowercentertitle,
            "lrtitle": lrtitle if lrtitle is not None else lowerrighttitle,
        }

        if titleloc is not None:
            tloc = str(titleloc).strip().lower()
            self._format_meta["titleloc"] = tloc
            if tloc in ("l", "left"):
                eff_title_align = "left"
            elif tloc in ("r", "right"):
                eff_title_align = "right"
            elif tloc in ("c", "center"):
                eff_title_align = "center"
            elif eff_title is not None:
                corner_map = {
                    "ul": "ultitle",
                    "upper left": "ultitle",
                    "upper_left": "ultitle",
                    "uc": "uctitle",
                    "upper center": "uctitle",
                    "upper_center": "uctitle",
                    "ur": "urtitle",
                    "upper right": "urtitle",
                    "upper_right": "urtitle",
                    "ll": "lltitle",
                    "lower left": "lltitle",
                    "lower_left": "lltitle",
                    "lc": "lctitle",
                    "lower center": "lctitle",
                    "lower_center": "lctitle",
                    "lr": "lrtitle",
                    "lower right": "lrtitle",
                    "lower_right": "lrtitle",
                }
                dest = corner_map.get(tloc)
                if dest is not None:
                    extra_titles[dest] = eff_title
                    eff_title = None

        # Unpack tuple/list title (e.g. from SubplotGrid.format(title=("A", "B")))
        if isinstance(eff_title, (tuple, list)):
            ax_idx = max(0, self.number - 1)
            if ax_idx < len(eff_title):
                eff_title = str(eff_title[ax_idx])
            elif len(eff_title) > 0:
                eff_title = str(eff_title[0])
            else:
                eff_title = None

        eff_abc: str | None = None
        abcstyle = extra_format_kwargs.get("abcstyle")
        if abc is False:
            eff_abc = ""
        elif abc is True:
            if abcstyle is not None:
                eff_abc = str(abcstyle)
            else:
                rc_abc = rc["abc"]
                eff_abc = str(rc_abc) if isinstance(rc_abc, str) and rc_abc else "a."
        elif abc is not None:
            eff_abc = str(abc)
        elif abcstyle is not None:
            eff_abc = str(abcstyle)

        return eff_title, eff_title_align, extra_titles, eff_abc

    def _format_resolve_spines_and_tick_locs(
        self,
        *,
        spines: Any,
        xloc: Any,
        yloc: Any,
        xspineloc: Any,
        yspineloc: Any,
        xtickloc: Any,
        ytickloc: Any,
        xticklabelloc: Any,
        yticklabelloc: Any,
        ticklabelloc: Any,
    ) -> dict[str, Any]:
        """Resolve spine visibility, offset spine tuples, and tick/label locations."""
        eff_xspineloc = xspineloc if xspineloc is not None else xloc
        eff_yspineloc = yspineloc if yspineloc is not None else yloc
        eff_xticklabelloc = xticklabelloc if xticklabelloc is not None else ticklabelloc
        eff_yticklabelloc = yticklabelloc if yticklabelloc is not None else ticklabelloc
        if eff_xticklabelloc is not None:
            self._format_meta["xticklabelloc"] = eff_xticklabelloc
        if eff_yticklabelloc is not None:
            self._format_meta["yticklabelloc"] = eff_yticklabelloc

        raw_xtickloc = xtickloc if xtickloc is not None else xloc
        raw_ytickloc = ytickloc if ytickloc is not None else yloc
        rust_x_tick_loc = _normalize_tick_side_for_rust(
            raw_xtickloc if raw_xtickloc is not None else eff_xticklabelloc, "x"
        )
        rust_y_tick_loc = _normalize_tick_side_for_rust(
            raw_ytickloc if raw_ytickloc is not None else eff_yticklabelloc, "y"
        )
        rust_xtick_loc = _normalize_tick_loc_for_rust(raw_xtickloc, "x")
        rust_ytick_loc = _normalize_tick_loc_for_rust(raw_ytickloc, "y")
        rust_xtick_label_loc = _normalize_tick_loc_for_rust(eff_xticklabelloc, "x")
        rust_ytick_label_loc = _normalize_tick_loc_for_rust(eff_yticklabelloc, "y")
        rust_x_spine_loc = _normalize_spine_loc_for_rust(eff_xspineloc)
        rust_y_spine_loc = _normalize_spine_loc_for_rust(eff_yspineloc)

        # Parse offset spine tuples: ("axes", frac) or ("outward", pt)
        pending_spine_offsets: list[tuple[str, float | None, float | None]] = []
        for ax_k, raw_sl, explicit_tl in (
            ("x", eff_xspineloc, xtickloc),
            ("y", eff_yspineloc, ytickloc),
        ):
            if isinstance(raw_sl, (tuple, list)) and len(raw_sl) == 2:
                okind = str(raw_sl[0]).strip().lower()
                try:
                    oval = float(raw_sl[1])
                except (TypeError, ValueError):
                    oval = None
                if oval is not None and okind in ("axes", "outward"):
                    if ax_k == "y":
                        oside = (
                            ("left" if oval < 0.5 else "right")
                            if okind == "axes"
                            else ("right" if self._is_twin_x else "left")
                        )
                        if explicit_tl is None and rust_y_tick_loc is None:
                            rust_y_tick_loc = oside
                    else:
                        oside = (
                            ("bottom" if oval < 0.5 else "top")
                            if okind == "axes"
                            else ("top" if self._is_twin_y else "bottom")
                        )
                        if explicit_tl is None and rust_x_tick_loc is None:
                            rust_x_tick_loc = oside
                    self._spine_offsets[oside] = (okind, oval)
                    if okind == "axes":
                        pending_spine_offsets.append((oside, oval, None))
                    else:
                        pending_spine_offsets.append((oside, None, oval))

        # Handle xloc/xspineloc="none"/"neither" and yloc/yspineloc="none"/"neither"
        # using partial spine dicts so unrelated spines (e.g. top/right hidden via rc) are never re-enabled.
        hide_x_ticks = False
        hide_y_ticks = False
        if rust_x_spine_loc == "neither":
            if spines is None:
                spines = {"top": False, "bottom": False}
            elif isinstance(spines, dict):
                spines = dict(spines)
                spines["top"] = False
                spines["bottom"] = False
            self.spines["top"]._visible = False
            self.spines["bottom"]._visible = False
            if xloc is not None and str(xloc).strip().lower() in (
                "none",
                "neither",
                "off",
                "false",
            ):
                hide_x_ticks = True
        elif rust_x_spine_loc in ("bottom", "top"):
            on_s, off_s = (
                ("bottom", "top") if rust_x_spine_loc == "bottom" else ("top", "bottom")
            )
            if spines is None:
                spines = {on_s: True, off_s: False}
            elif isinstance(spines, dict):
                spines = dict(spines)
                spines.setdefault(on_s, True)
                spines.setdefault(off_s, False)
            self.spines[on_s]._visible = True
            self.spines[off_s]._visible = False

        if rust_y_spine_loc == "neither":
            if spines is None:
                spines = {"left": False, "right": False}
            elif isinstance(spines, dict):
                spines = dict(spines)
                spines["left"] = False
                spines["right"] = False
            self.spines["left"]._visible = False
            self.spines["right"]._visible = False
            if yloc is not None and str(yloc).strip().lower() in (
                "none",
                "neither",
                "off",
                "false",
            ):
                hide_y_ticks = True
        elif rust_y_spine_loc in ("left", "right"):
            on_s, off_s = (
                ("left", "right") if rust_y_spine_loc == "left" else ("right", "left")
            )
            if spines is None:
                spines = {on_s: True, off_s: False}
            elif isinstance(spines, dict):
                spines = dict(spines)
                spines.setdefault(on_s, True)
                spines.setdefault(off_s, False)
            self.spines[on_s]._visible = True
            self.spines[off_s]._visible = False

        return {
            "spines": spines,
            "rust_x_tick_loc": rust_x_tick_loc,
            "rust_y_tick_loc": rust_y_tick_loc,
            "rust_xtick_loc": rust_xtick_loc,
            "rust_ytick_loc": rust_ytick_loc,
            "rust_xtick_label_loc": rust_xtick_label_loc,
            "rust_ytick_label_loc": rust_ytick_label_loc,
            "rust_x_spine_loc": rust_x_spine_loc,
            "rust_y_spine_loc": rust_y_spine_loc,
            "pending_spine_offsets": pending_spine_offsets,
            "hide_x_ticks": hide_x_ticks,
            "hide_y_ticks": hide_y_ticks,
        }

    def _format_resolve_tick_and_grid_style(
        self,
        *,
        spines: Any,
        tickdir: str | None,
        xtickdir: str | None,
        ytickdir: str | None,
        tickdirection: str | None,
        xtickdirection: str | None,
        ytickdirection: str | None,
        ticklen: float | str | None,
        xticklen: float | str | None,
        yticklen: float | str | None,
        tickminorlen: float | str | None,
        xtickminorlen: float | str | None,
        ytickminorlen: float | str | None,
        ticklenratio: float | None,
        xticklenratio: float | None,
        yticklenratio: float | None,
        tickwidth: float | str | None,
        xtickwidth: float | str | None,
        ytickwidth: float | str | None,
        linewidth: float | str | None,
        fontsize: float | str | None,
        labelsize: float | str | None,
        ticklabelsize: float | str | None,
        grid: bool | None,
        xgrid: bool | None,
        ygrid: bool | None,
        minor: bool | None,
        xminor: bool | None,
        yminor: bool | None,
        gridminor: bool | None,
        xgridminor: bool | None,
        ygridminor: bool | None,
        tickminor: bool | None,
        xtickminor: bool | None,
        ytickminor: bool | None,
        thetagrid: bool | None,
        rgrid: bool | None,
        extra_format_kwargs: dict[str, Any],
    ) -> dict[str, Any]:
        """Resolve tick geometry, label sizes, grid flags, and minor tick flags."""
        eff_tickdir = tickdir if tickdir is not None else tickdirection
        eff_xtickdir = (
            xtickdir
            if xtickdir is not None
            else (xtickdirection if xtickdirection is not None else eff_tickdir)
        )
        eff_ytickdir = (
            ytickdir
            if ytickdir is not None
            else (ytickdirection if ytickdirection is not None else eff_tickdir)
        )

        eff_xticklen = _coerce_unit_pt(xticklen if xticklen is not None else ticklen)
        eff_yticklen = _coerce_unit_pt(yticklen if yticklen is not None else ticklen)
        eff_xtickminorlen = _coerce_unit_pt(
            xtickminorlen if xtickminorlen is not None else tickminorlen
        )
        eff_ytickminorlen = _coerce_unit_pt(
            ytickminorlen if ytickminorlen is not None else tickminorlen
        )
        if eff_xticklen is not None:
            self._xticklen_pt = eff_xticklen
        if eff_yticklen is not None:
            self._yticklen_pt = eff_yticklen
        eff_xlen_ratio = xticklenratio if xticklenratio is not None else ticklenratio
        eff_ylen_ratio = yticklenratio if yticklenratio is not None else ticklenratio
        if eff_xlen_ratio is not None:
            self._format_meta["xticklenratio"] = float(eff_xlen_ratio)
        if eff_ylen_ratio is not None:
            self._format_meta["yticklenratio"] = float(eff_ylen_ratio)

        eff_lw_pt = _coerce_unit_pt(linewidth)
        eff_axes_lw_pt = _coerce_unit_pt(extra_format_kwargs.get("axeslinewidth"))
        if spines is None and (
            (eff_axes_lw_pt is not None and eff_axes_lw_pt <= 0.0)
            or (eff_lw_pt is not None and eff_lw_pt <= 0.0)
        ):
            spines = "none"
        eff_xtickwidth = self._coerce_tickwidth_pt(
            xtickwidth if xtickwidth is not None else tickwidth
        )
        eff_ytickwidth = self._coerce_tickwidth_pt(
            ytickwidth if ytickwidth is not None else tickwidth
        )
        if eff_xtickwidth is None and eff_lw_pt is not None:
            eff_xtickwidth = eff_lw_pt
        if eff_ytickwidth is None and eff_lw_pt is not None:
            eff_ytickwidth = eff_lw_pt
        if eff_xtickwidth is not None:
            self._xtickwidth_pt = eff_xtickwidth
        if eff_ytickwidth is not None:
            self._ytickwidth_pt = eff_ytickwidth
        xwr = extra_format_kwargs.get(
            "xtickwidthratio", extra_format_kwargs.get("tickwidthratio")
        )
        ywr = extra_format_kwargs.get(
            "ytickwidthratio", extra_format_kwargs.get("tickwidthratio")
        )
        if xwr is not None:
            self._format_meta["xtickwidthratio"] = float(xwr)
        if ywr is not None:
            self._format_meta["ytickwidthratio"] = float(ywr)

        # Guard non-positive tick widths (Rust requires positive finite tick_width_pt)
        if eff_xtickwidth is not None and eff_xtickwidth <= 0.0:
            eff_xticklen = 0.0
            eff_xtickwidth = None
        if eff_ytickwidth is not None and eff_ytickwidth <= 0.0:
            eff_yticklen = 0.0
            eff_ytickwidth = None

        eff_fontsize = _coerce_unit_pt(fontsize)
        eff_labelsize = labelsize if labelsize is not None else eff_fontsize
        eff_ticklabelsize = ticklabelsize if ticklabelsize is not None else eff_fontsize

        gx = xgrid if xgrid is not None else (grid if grid is not None else thetagrid)
        gy = ygrid if ygrid is not None else (grid if grid is not None else rgrid)
        gmx = xgridminor if xgridminor is not None else gridminor
        gmy = ygridminor if ygridminor is not None else gridminor
        gridwhich = extra_format_kwargs.get("gridwhich")
        if gridwhich is not None:
            gw = str(gridwhich).strip().lower()
            if gw == "major":
                gx = True if gx is None else gx
                gy = True if gy is None else gy
                gmx = False if gmx is None else gmx
                gmy = False if gmy is None else gmy
            elif gw == "minor":
                gx = False if gx is None else gx
                gy = False if gy is None else gy
                gmx = True if gmx is None else gmx
                gmy = True if gmy is None else gmy
            elif gw == "both":
                gx = True if gx is None else gx
                gy = True if gy is None else gy
                gmx = True if gmx is None else gmx
                gmy = True if gmy is None else gmy
            else:
                raise ValueError(
                    f"Unknown gridwhich {gridwhich!r}; expected one of 'major', 'minor', 'both'"
                )

        eff_minor = tickminor if tickminor is not None else minor
        mx = (
            xminor
            if xminor is not None
            else (xtickminor if xtickminor is not None else eff_minor)
        )
        my = (
            yminor
            if yminor is not None
            else (ytickminor if ytickminor is not None else eff_minor)
        )
        return {
            "spines": spines,
            "eff_xtickdir": eff_xtickdir,
            "eff_ytickdir": eff_ytickdir,
            "eff_xticklen": eff_xticklen,
            "eff_yticklen": eff_yticklen,
            "eff_xtickminorlen": eff_xtickminorlen,
            "eff_ytickminorlen": eff_ytickminorlen,
            "eff_xtickwidth": eff_xtickwidth,
            "eff_ytickwidth": eff_ytickwidth,
            "eff_lw_pt": eff_lw_pt,
            "eff_axes_lw_pt": eff_axes_lw_pt,
            "eff_labelsize": eff_labelsize,
            "eff_ticklabelsize": eff_ticklabelsize,
            "gx": gx,
            "gy": gy,
            "gmx": gmx,
            "gmy": gmy,
            "mx": mx,
            "my": my,
        }

    def _format_resolve_scales_and_limits(
        self,
        *,
        xlim: tuple[float, float] | None,
        ylim: tuple[float, float] | None,
        xmin: float | None,
        xmax: float | None,
        ymin: float | None,
        ymax: float | None,
        xbounds: tuple[float, float] | None,
        ybounds: tuple[float, float] | None,
        xscale: Any,
        yscale: Any,
        zscale: Any,
        xreverse: bool | None,
        invert_x: bool | None,
        yreverse: bool | None,
        invert_y: bool | None,
        get_ax_layout: Any,
    ) -> dict[str, Any]:
        """Resolve axis scales, datetime inference, inversion flags, and numeric limits/bounds."""
        ix = invert_x if invert_x is not None else xreverse
        iy = invert_y if invert_y is not None else yreverse
        if ix is not None:
            self._invert_x = bool(ix)
            self._user_invert_x = True
            self._auto_inverted_x = False
        if iy is not None:
            self._invert_y = bool(iy)
            self._user_invert_y = True
            self._auto_inverted_y = False

        resolved_xscale = self._resolve_scale_arg(xscale)
        resolved_yscale = self._resolve_scale_arg(yscale)
        resolved_zscale = self._resolve_scale_arg(zscale)

        if self._is_datetime_scale_spec(resolved_xscale):
            self._is_datetime_x = True
        if self._is_datetime_scale_spec(resolved_yscale):
            self._is_datetime_y = True

        x_has_dt_scalar = (
            (
                xlim is not None
                and (
                    _mp_data.is_datetime_scalar(xlim[0])
                    or _mp_data.is_datetime_scalar(xlim[1])
                )
            )
            or _mp_data.is_datetime_scalar(xmin)
            or _mp_data.is_datetime_scalar(xmax)
            or (
                xbounds is not None
                and (
                    _mp_data.is_datetime_scalar(xbounds[0])
                    or _mp_data.is_datetime_scalar(xbounds[1])
                )
            )
        )
        y_has_dt_scalar = (
            (
                ylim is not None
                and (
                    _mp_data.is_datetime_scalar(ylim[0])
                    or _mp_data.is_datetime_scalar(ylim[1])
                )
            )
            or _mp_data.is_datetime_scalar(ymin)
            or _mp_data.is_datetime_scalar(ymax)
            or (
                ybounds is not None
                and (
                    _mp_data.is_datetime_scalar(ybounds[0])
                    or _mp_data.is_datetime_scalar(ybounds[1])
                )
            )
        )
        if x_has_dt_scalar:
            self._is_datetime_x = True
            if resolved_xscale is None:
                resolved_xscale = "datetime"
        if y_has_dt_scalar:
            self._is_datetime_y = True
            if resolved_yscale is None:
                resolved_yscale = "datetime"

        eff_xlim: tuple[float, float] | None = None
        if xlim is not None:
            x0_raw, x1_raw = xlim[0], xlim[1]
            if x0_raw is None or x1_raw is None:
                cur_x_lo, cur_x_hi = self.get_xlim()
                eff_xlim = (
                    _mp_data.coerce_coord_scalar(x0_raw)
                    if x0_raw is not None
                    else float(cur_x_lo),
                    _mp_data.coerce_coord_scalar(x1_raw)
                    if x1_raw is not None
                    else float(cur_x_hi),
                )
            else:
                eff_xlim = (
                    _mp_data.coerce_coord_scalar(x0_raw),
                    _mp_data.coerce_coord_scalar(x1_raw),
                )

        eff_ylim: tuple[float, float] | None = None
        if ylim is not None:
            y0_raw, y1_raw = ylim[0], ylim[1]
            if y0_raw is None or y1_raw is None:
                cur_y_lo, cur_y_hi = self.get_ylim()
                eff_ylim = (
                    _mp_data.coerce_coord_scalar(y0_raw)
                    if y0_raw is not None
                    else float(cur_y_lo),
                    _mp_data.coerce_coord_scalar(y1_raw)
                    if y1_raw is not None
                    else float(cur_y_hi),
                )
            else:
                eff_ylim = (
                    _mp_data.coerce_coord_scalar(y0_raw),
                    _mp_data.coerce_coord_scalar(y1_raw),
                )

        eff_xbounds: tuple[float, float] | None = (
            (
                _mp_data.coerce_coord_scalar(xbounds[0]),
                _mp_data.coerce_coord_scalar(xbounds[1]),
            )
            if xbounds is not None
            else None
        )
        eff_ybounds: tuple[float, float] | None = (
            (
                _mp_data.coerce_coord_scalar(ybounds[0]),
                _mp_data.coerce_coord_scalar(ybounds[1]),
            )
            if ybounds is not None
            else None
        )

        if eff_xlim is None and (xmin is not None or xmax is not None):
            ax_lay = get_ax_layout()
            cur_x = (
                ax_lay.get("x_bounds", [0.0, 1.0]) if ax_lay is not None else [0.0, 1.0]
            )
            eff_xlim = (float(cur_x[0]), float(cur_x[1]))
        if eff_xlim is not None and (xmin is not None or xmax is not None):
            eff_xlim = (
                _mp_data.coerce_coord_scalar(xmin) if xmin is not None else eff_xlim[0],
                _mp_data.coerce_coord_scalar(xmax) if xmax is not None else eff_xlim[1],
            )

        if eff_ylim is None and (ymin is not None or ymax is not None):
            ax_lay = get_ax_layout()
            cur_y = (
                ax_lay.get("y_bounds", [0.0, 1.0]) if ax_lay is not None else [0.0, 1.0]
            )
            eff_ylim = (float(cur_y[0]), float(cur_y[1]))
        if eff_ylim is not None and (ymin is not None or ymax is not None):
            eff_ylim = (
                _mp_data.coerce_coord_scalar(ymin) if ymin is not None else eff_ylim[0],
                _mp_data.coerce_coord_scalar(ymax) if ymax is not None else eff_ylim[1],
            )

        return {
            "ix": ix,
            "iy": iy,
            "resolved_xscale": resolved_xscale,
            "resolved_yscale": resolved_yscale,
            "resolved_zscale": resolved_zscale,
            "eff_xlim": eff_xlim,
            "eff_ylim": eff_ylim,
            "eff_xbounds": eff_xbounds,
            "eff_ybounds": eff_ybounds,
        }

    def _format_apply_projection_kwargs(
        self,
        *,
        rlim: tuple[float, float] | None,
        rmin: float | None,
        rmax: float | None,
        r0: float | None,
        rlabelpos: float | None,
        rborder: bool | None,
        rscale: str | None,
        theta0: float | str | None,
        thetadir: float | int | str | None,
        thetalim: tuple[float, float] | None,
        thetamin: float | None,
        thetamax: float | None,
        thetalines: Any,
        theta_step_deg: float | None,
        rlabel: str | None,
        tlabel: str | None,
        llabel: str | None,
        alabel: str | None,
        blabel: str | None,
        clabel: str | None,
        thetalabel: str | None,
        corrlabel: str | None,
        thetaunit: str | None,
        quadrant: int | str | None,
        corrlocator: Any,
        corr_ticks: Sequence[float] | None,
        ref_std: float | None,
        refstd: float | None,
        show_rmsd: bool | None,
        lon0: float | None,
        center_lon: float | None,
        lonlim: tuple[float, float] | None,
        latlim: tuple[float, float] | None,
        boundinglat: float | None,
        extent: Sequence[float] | None,
        lonlines: Any,
        lon_step: float | None,
        latlines: Any,
        lat_step: float | None,
        lonlocator: Any,
        latlocator: Any,
        coast: bool | None,
        borders: bool | None,
        innerborders: bool | str | None,
        rivers: bool | None,
        lakes: bool | None,
        land: Any,
        landcolor: str | None,
        ocean: Any,
        oceancolor: str | None,
        coastcolor: str | None,
        bordercolor: str | None,
        innerborderscolor: str | None,
        rivercolor: str | None,
        lakecolor: str | None,
        longrid: bool | None,
        latgrid: bool | None,
        geogridminor: bool | None,
        gridminor: bool | None,
        labels: Any,
        lonlabels: Any,
        latlabels: Any,
        rotate_labels: bool | None,
        rotatelabels: bool | None,
        dms: bool | None,
        round: bool | None,
        round_boundary: bool | None,
        basemap: BasemapName | str | None,
        eff_xlim: tuple[float, float] | None,
        eff_ylim: tuple[float, float] | None,
        extra_format_kwargs: dict[str, Any],
    ) -> tuple[tuple[float, float] | None, tuple[float, float] | None]:
        """Delegate Ternary, Polar, Taylor, Geo, Globe3D, and basemap formatting kwargs."""
        # Route Ternary vertex labels before polar configuration
        if self._is_ternary:
            eff_tlab = tlabel if tlabel is not None else alabel
            eff_llab = llabel if llabel is not None else blabel
            eff_rlab = rlabel if rlabel is not None else clabel
            if eff_tlab is not None:
                self.set_tlabel(eff_tlab)
            if eff_llab is not None:
                self.set_llabel(eff_llab)
            if eff_rlab is not None:
                self.set_rlabel(eff_rlab)

        # Route Polar configuration directly to Rust `configure_polar`
        eff_polar_rlabel = None if self._is_ternary else rlabel
        eff_theta0 = _parse_polar_theta0(theta0)
        eff_thetadir = _parse_polar_thetadir(thetadir)
        eff_thetalim: tuple[float, float] | None = (
            (float(thetalim[0]), float(thetalim[1])) if thetalim is not None else None
        )
        if thetamin is not None or thetamax is not None:
            if eff_thetalim is not None:
                eff_thetalim = (
                    float(thetamin) if thetamin is not None else eff_thetalim[0],
                    float(thetamax) if thetamax is not None else eff_thetalim[1],
                )
            else:
                eff_thetalim = (
                    float(thetamin) if thetamin is not None else 0.0,
                    float(thetamax) if thetamax is not None else 360.0,
                )
        eff_r_scale_log = _parse_polar_rscale(rscale)
        eff_theta_step = _coerce_step_deg(
            theta_step_deg if theta_step_deg is not None else thetalines
        )
        if any(
            v is not None
            for v in (
                eff_theta0,
                eff_thetadir,
                eff_thetalim,
                r0,
                rlabelpos,
                rborder,
                eff_r_scale_log,
                eff_theta_step,
                thetalabel,
                eff_polar_rlabel,
            )
        ):
            self._handle.configure_polar(
                self._id,
                theta0_deg=eff_theta0,
                theta_dir=eff_thetadir,
                thetalim=eff_thetalim,
                r0=float(r0) if r0 is not None else None,
                r_label_pos_deg=float(rlabelpos) if rlabelpos is not None else None,
                show_r_border=bool(rborder) if rborder is not None else None,
                r_scale_log=eff_r_scale_log,
                theta_step_deg=eff_theta_step,
                theta_label=str(thetalabel) if thetalabel is not None else None,
                r_label=str(eff_polar_rlabel) if eff_polar_rlabel is not None else None,
            )

        # Support geo lonlocator/latlocator as aliases for lonlines/latlines
        if lonlines is None and lonlocator is not None:
            lonlines = lonlocator
        if latlines is None and latlocator is not None:
            latlines = latlocator

        eff_center_lon = (
            float(center_lon)
            if center_lon is not None
            else (float(lon0) if lon0 is not None else None)
        )
        eff_lonlim: tuple[float, float] | None = (
            (float(lonlim[0]), float(lonlim[1])) if lonlim is not None else None
        )
        eff_latlim: tuple[float, float] | None = (
            (float(latlim[0]), float(latlim[1])) if latlim is not None else None
        )
        lonmin = extra_format_kwargs.get("lonmin")
        lonmax = extra_format_kwargs.get("lonmax")
        if eff_lonlim is None and (lonmin is not None or lonmax is not None):
            eff_lonlim = (
                float(lonmin) if lonmin is not None else -180.0,
                float(lonmax) if lonmax is not None else 180.0,
            )
        latmin = extra_format_kwargs.get("latmin")
        latmax = extra_format_kwargs.get("latmax")
        if eff_latlim is None and (latmin is not None or latmax is not None):
            eff_latlim = (
                float(latmin) if latmin is not None else -90.0,
                float(latmax) if latmax is not None else 90.0,
            )
        if extent is not None and len(extent) == 4:
            if eff_lonlim is None:
                eff_lonlim = (float(extent[0]), float(extent[1]))
            if eff_latlim is None:
                eff_latlim = (float(extent[2]), float(extent[3]))
        eff_lon_step_arg, eff_lon_lines = _coerce_geo_lines(lonlines)
        eff_lat_step_arg, eff_lat_lines = _coerce_geo_lines(latlines)
        eff_lon_step = float(lon_step) if lon_step is not None else eff_lon_step_arg
        eff_lat_step = float(lat_step) if lat_step is not None else eff_lat_step_arg
        eff_round = round_boundary if round_boundary is not None else round
        eff_geo_minor = geogridminor if geogridminor is not None else gridminor
        eff_rotate_labels = rotate_labels if rotate_labels is not None else rotatelabels
        (
            show_geo_labels,
            show_lon_labels,
            show_lat_labels,
            lon_label_sides,
            lat_label_sides,
        ) = _parse_geo_label_sides(labels, lonlabels, latlabels)
        eff_geo_ocean = _resolve_geo_color_arg(
            ocean, oceancolor, str(rc.get("ocean.color", "#cfe5f5") or "#cfe5f5")
        )
        eff_geo_land = _resolve_geo_color_arg(
            land, landcolor, str(rc.get("land.color", "#eae4d8") or "#eae4d8")
        )
        eff_innerborders: bool | None
        eff_innerborders_color: str | None
        if isinstance(innerborders, str):
            if innerborders.strip().lower() in ("none", "false", ""):
                eff_innerborders = False
                eff_innerborders_color = innerborderscolor
            else:
                eff_innerborders = True
                eff_innerborders_color = (
                    innerborderscolor if innerborderscolor is not None else innerborders
                )
        elif innerborders is not None:
            eff_innerborders = bool(innerborders)
            eff_innerborders_color = innerborderscolor
        else:
            eff_innerborders = True if innerborderscolor is not None else None
            eff_innerborders_color = innerborderscolor

        has_geo_kwargs = any(
            v is not None
            for v in (
                eff_center_lon,
                coast,
                longrid,
                latgrid,
                eff_geo_ocean,
                eff_geo_land,
                borders,
                eff_innerborders,
                rivers,
                eff_lonlim,
                eff_latlim,
                boundinglat,
                eff_lon_step,
                eff_lat_step,
                eff_lon_lines,
                eff_lat_lines,
                show_geo_labels,
                show_lon_labels,
                show_lat_labels,
                lon_label_sides,
                lat_label_sides,
                eff_rotate_labels,
                dms,
                lakes,
                eff_round,
                geogridminor,
                gridminor if self.projection == "geo" else None,
                coastcolor,
                bordercolor,
                eff_innerborders_color,
                rivercolor,
                lakecolor,
            )
        )
        eff_quadrant = _parse_taylor_quadrant(quadrant)
        eff_ref_std = ref_std if ref_std is not None else refstd
        eff_corr_ticks = _parse_taylor_corr_ticks(
            corr_ticks if corr_ticks is not None else corrlocator
        )
        std_max = extra_format_kwargs.get("std_max")
        has_taylor_kwargs = any(
            v is not None
            for v in (
                eff_quadrant,
                eff_ref_std,
                show_rmsd,
                rlim,
                rmin,
                rmax,
                std_max,
                eff_corr_ticks,
                thetaunit,
                corrlabel,
            )
        )

        if basemap is not None:
            self._handle.set_basemap(self._id, str(basemap))

        if has_geo_kwargs or has_taylor_kwargs:
            proj_name = self.projection

            if proj_name == "taylor" and has_taylor_kwargs:
                new_std_max: float | None = None
                if rlim is not None:
                    new_std_max = float(rlim[1])
                elif rmax is not None:
                    new_std_max = float(rmax)
                elif std_max is not None:
                    new_std_max = float(std_max)
                self._handle.configure_taylor(
                    self._id,
                    quadrant=eff_quadrant,
                    ref_std=float(eff_ref_std) if eff_ref_std is not None else None,
                    show_rmsd=bool(show_rmsd) if show_rmsd is not None else None,
                    std_max=new_std_max,
                    corr_ticks=eff_corr_ticks,
                    theta_unit=str(thetaunit) if thetaunit is not None else None,
                    corr_label=str(corrlabel) if corrlabel is not None else None,
                )
            elif rlim is not None or rmin is not None or rmax is not None:
                if eff_ylim is None:
                    if rlim is not None:
                        eff_ylim = (float(rlim[0]), float(rlim[1]))
                    else:
                        r_lo = float(rmin) if rmin is not None else 0.0
                        r_hi = float(rmax) if rmax is not None else 1.0
                        eff_ylim = (r_lo, r_hi)

            if proj_name == "geo" and has_geo_kwargs:
                show_grat = (
                    bool(longrid or latgrid)
                    if (longrid is not None or latgrid is not None)
                    else None
                )
                self._handle.configure_geo(
                    self._id,
                    center_lon=eff_center_lon,
                    show_coastlines=bool(coast) if coast is not None else None,
                    show_graticules=show_grat,
                    ocean_color=eff_geo_ocean,
                    land_color=eff_geo_land,
                    show_borders=bool(borders) if borders is not None else None,
                    show_rivers=bool(rivers) if rivers is not None else None,
                    lonlim=eff_lonlim,
                    latlim=eff_latlim,
                    boundinglat=float(boundinglat) if boundinglat is not None else None,
                    lon_step=eff_lon_step,
                    lat_step=eff_lat_step,
                    show_labels=show_geo_labels,
                    show_lon_labels=show_lon_labels,
                    show_lat_labels=show_lat_labels,
                    dms=bool(dms) if dms is not None else None,
                    show_lakes=bool(lakes) if lakes is not None else None,
                    round_boundary=bool(eff_round) if eff_round is not None else None,
                    show_minor_graticules=(
                        bool(eff_geo_minor) if eff_geo_minor is not None else None
                    ),
                    coast_color=str(coastcolor) if coastcolor is not None else None,
                    border_color=str(bordercolor) if bordercolor is not None else None,
                    river_color=str(rivercolor) if rivercolor is not None else None,
                    lake_color=str(lakecolor) if lakecolor is not None else None,
                    innerborders=eff_innerborders,
                    innerborders_color=(
                        str(eff_innerborders_color)
                        if eff_innerborders_color is not None
                        else None
                    ),
                    lon_label_sides=lon_label_sides,
                    lat_label_sides=lat_label_sides,
                    rotate_labels=(
                        bool(eff_rotate_labels)
                        if eff_rotate_labels is not None
                        else None
                    ),
                    lon_lines=eff_lon_lines,
                    lat_lines=eff_lat_lines,
                )
                self._format_sync_geo_gridliner(
                    lonlocator=lonlocator,
                    latlocator=latlocator,
                    labels=labels,
                    lonlabels=lonlabels,
                    latlabels=latlabels,
                    show_geo_labels=show_geo_labels,
                )
                # Keep Rust x_bounds/y_bounds synced with geo lonlim/latlim on geo insets
                # so host zoom indicator rectangles map to the exact (lonlim, latlim) box.
                if self._is_inset:
                    if eff_lonlim is not None and eff_xlim is None:
                        eff_xlim = eff_lonlim
                    if eff_latlim is not None and eff_ylim is None:
                        eff_ylim = eff_latlim
            elif proj_name == "globe3d" and any(
                v is not None
                for v in (
                    coast,
                    borders,
                    rivers,
                    land,
                    landcolor,
                    ocean,
                    oceancolor,
                    longrid,
                    latgrid,
                )
            ):
                self._format_update_globe3d(
                    coast=coast,
                    borders=borders,
                    rivers=rivers,
                    longrid=longrid,
                    latgrid=latgrid,
                    eff_geo_ocean=eff_geo_ocean,
                    eff_geo_land=eff_geo_land,
                )
            elif has_geo_kwargs:
                import warnings as _warnings

                _warnings.warn(
                    "Ignoring geographic formatting keyword(s) on non-geographic axes.",
                    UserWarning,
                    stacklevel=3,
                )

        return eff_xlim, eff_ylim

    def _format_sync_geo_gridliner(
        self,
        *,
        lonlocator: Any,
        latlocator: Any,
        labels: Any,
        lonlabels: Any,
        latlabels: Any,
        show_geo_labels: bool | None,
    ) -> None:
        """Synchronize Cartopy-compatible gridliner proxy & toggle geo border labels."""
        gl = self.gridlines_major
        if lonlocator is not None:
            gl.xlocator = lonlocator
        if latlocator is not None:
            gl.ylocator = latlocator
        bflags = self._border_flags()
        has_multi = (
            self._figure is not None and len(getattr(self._figure, "_axes", ())) > 1
        )
        lbl_tok = str(labels).strip().lower() if isinstance(labels, str) else None
        if lbl_tok in ("both", "all"):
            top_on = bflags["top"] if has_multi else True
            bot_on = bflags["bottom"] if has_multi else True
            left_on = bflags["left"] if has_multi else True
            right_on = bflags["right"] if has_multi else True
        elif labels is True or show_geo_labels is True:
            top_on = False
            bot_on = bflags["bottom"] if has_multi else True
            left_on = bflags["left"] if has_multi else True
            right_on = False
        elif labels is False or show_geo_labels is False:
            top_on = bot_on = left_on = right_on = False
        else:
            top_on = gl.top_labels
            bot_on = gl.bottom_labels
            left_on = gl.left_labels
            right_on = gl.right_labels

        if lonlabels is not None:
            lon_tok = (
                str(lonlabels).strip().lower() if isinstance(lonlabels, str) else None
            )
            if lon_tok in ("both", "all", "bt", "tb", "lrtb", "lrbt"):
                top_on = bflags["top"] if has_multi else True
                bot_on = bflags["bottom"] if has_multi else True
            elif lon_tok in ("t", "top"):
                top_on = bflags["top"] if has_multi else True
                bot_on = False
            elif lon_tok in ("b", "bottom") or lonlabels is True:
                bot_on = bflags["bottom"] if has_multi else True
                top_on = False
            elif lonlabels is False or lon_tok in ("", "none", "false", "off"):
                top_on = bot_on = False

        if latlabels is not None:
            lat_tok = (
                str(latlabels).strip().lower() if isinstance(latlabels, str) else None
            )
            if lat_tok in ("both", "all", "lr", "rl", "lrtb", "lrbt"):
                left_on = bflags["left"] if has_multi else True
                right_on = bflags["right"] if has_multi else True
            elif lat_tok in ("r", "right"):
                right_on = bflags["right"] if has_multi else True
                left_on = False
            elif lat_tok in ("l", "left") or latlabels is True:
                left_on = bflags["left"] if has_multi else True
                right_on = False
            elif latlabels is False or lat_tok in ("", "none", "false", "off"):
                left_on = right_on = False

        self._toggle_gridliner_labels(top=top_on, bottom=bot_on)
        self._toggle_gridliner_labels(left=left_on, right=right_on)

    def _format_update_globe3d(
        self,
        *,
        coast: bool | None,
        borders: bool | None,
        rivers: bool | None,
        longrid: bool | None,
        latgrid: bool | None,
        eff_geo_ocean: str | None,
        eff_geo_land: str | None,
    ) -> None:
        """Apply geo feature toggles onto a 3D orthographic globe projection."""
        spec_axes = None
        try:
            spec_doc = json.loads(self._handle.spec_meta_json())
            spec_axes = self._find_ax_spec_in_doc(spec_doc, self._id)
        except Exception:
            spec_axes = None
        proj_obj = spec_axes.get("projection") if isinstance(spec_axes, dict) else None
        g_cfg = (
            proj_obj["Globe3D"]
            if isinstance(proj_obj, dict) and "Globe3D" in proj_obj
            else {}
        )
        cam = g_cfg.get("camera") or {}
        show_grat = (
            bool(longrid or latgrid)
            if (longrid is not None or latgrid is not None)
            else bool(g_cfg.get("show_graticules", True))
        )
        globe_ocean = (
            eff_geo_ocean
            if eff_geo_ocean is not None
            else _color_obj_to_hex(g_cfg.get("ocean_color"))
        )
        globe_land = (
            eff_geo_land
            if eff_geo_land is not None
            else _color_obj_to_hex(g_cfg.get("land_color"))
        )
        self._handle.set_axes_projection_globe(
            self._id,
            elev=cam.get("elev_deg"),
            azim=cam.get("azim_deg"),
            distance=cam.get("distance"),
            show_coastlines=bool(coast)
            if coast is not None
            else bool(g_cfg.get("show_coastlines", True)),
            show_graticules=show_grat,
            ocean_color=globe_ocean,
            land_color=globe_land,
            show_borders=bool(borders)
            if borders is not None
            else bool(g_cfg.get("show_borders", False)),
            show_rivers=bool(rivers)
            if rivers is not None
            else bool(g_cfg.get("show_rivers", False)),
        )

    def _format_resolve_ticks_locators_formatters(
        self,
        *,
        xticks: Any,
        yticks: Any,
        xticklabels: Sequence[str] | None,
        yticklabels: Sequence[str] | None,
        xlocator: Any,
        ylocator: Any,
        xformatter: Any,
        yformatter: Any,
        rlines: Any,
        rlim: tuple[float, float] | None,
        rmax: float | None,
        eff_xlim: tuple[float, float] | None,
        eff_ylim: tuple[float, float] | None,
        hide_x_ticks: bool,
        hide_y_ticks: bool,
        get_ax_layout: Any,
    ) -> dict[str, Any]:
        """Resolve declarative Rust LocatorSpec/FormatterSpec or eager Python fallback ticks."""
        eff_xticks: Any = xticks
        eff_yticks: Any = yticks
        if eff_yticks is None and rlines is not None:
            if isinstance(rlines, (int, float, np.integer, np.floating)):
                step_r = float(rlines)
                if step_r > 0.0:
                    r_lo_lim, r_hi_lim = (
                        (float(rlim[0]), float(rlim[1]))
                        if rlim is not None
                        else (
                            eff_ylim
                            if eff_ylim is not None
                            else (0.0, float(rmax) if rmax is not None else 1.0)
                        )
                    )
                    k0 = int(np.ceil((r_lo_lim - 1e-9) / step_r))
                    k1 = int(np.floor((r_hi_lim + 1e-9) / step_r))
                    eff_yticks = [
                        float(np.round(k * step_r, 10)) for k in range(k0, k1 + 1)
                    ]
            elif isinstance(rlines, (list, tuple, np.ndarray)):
                eff_yticks = [
                    float(v) for v in np.asarray(rlines, dtype=np.float64).ravel()
                ]

        eff_xticklabels: list[str] | None = (
            list(xticklabels) if xticklabels is not None else None
        )
        eff_yticklabels: list[str] | None = (
            list(yticklabels) if yticklabels is not None else None
        )
        eff_x_locator: Any = None
        eff_y_locator: Any = None
        eff_x_formatter: Any = None
        eff_y_formatter: Any = None
        loc_x_obj: Any = None
        loc_y_obj: Any = None

        if eff_xticks is None and xlocator is not None:
            eff_x_locator, loc_x_obj = _extract_locator_spec(xlocator)
            if eff_x_locator is None and loc_x_obj is not None:
                if eff_xlim is not None:
                    lo_x, hi_x = eff_xlim
                else:
                    ax_lay = get_ax_layout()
                    bx = (
                        ax_lay.get("x_bounds", [0.0, 1.0])
                        if ax_lay is not None
                        else [0.0, 1.0]
                    )
                    lo_x, hi_x = float(bx[0]), float(bx[1])
                eff_xticks = [float(v) for v in loc_x_obj.tick_values(lo_x, hi_x)]

        if eff_yticks is None and ylocator is not None:
            eff_y_locator, loc_y_obj = _extract_locator_spec(ylocator)
            if eff_y_locator is None and loc_y_obj is not None:
                if eff_ylim is not None:
                    lo_y, hi_y = eff_ylim
                else:
                    ax_lay = get_ax_layout()
                    by = (
                        ax_lay.get("y_bounds", [0.0, 1.0])
                        if ax_lay is not None
                        else [0.0, 1.0]
                    )
                    lo_y, hi_y = float(by[0]), float(by[1])
                eff_yticks = [float(v) for v in loc_y_obj.tick_values(lo_y, hi_y)]

        if eff_xticklabels is None and xformatter is not None:
            eff_x_formatter, fmt_x_obj = _extract_formatter_spec(xformatter)
            if eff_x_formatter is None and fmt_x_obj is not None:
                if eff_xticks is not None:
                    x_vals = [float(v) for v in eff_xticks]
                elif loc_x_obj is not None:
                    if eff_xlim is not None:
                        lo_x, hi_x = eff_xlim
                    else:
                        ax_lay = get_ax_layout()
                        bx = (
                            ax_lay.get("x_bounds", [0.0, 1.0])
                            if ax_lay is not None
                            else [0.0, 1.0]
                        )
                        lo_x, hi_x = float(bx[0]), float(bx[1])
                    x_vals = [float(v) for v in loc_x_obj.tick_values(lo_x, hi_x)]
                else:
                    ax_lay = get_ax_layout()
                    maj = ((ax_lay or {}).get("x_ticks") or {}).get("major") or []
                    x_vals = [float(t["value"]) for t in maj]
                eff_xticklabels = fmt_x_obj.format_ticks(x_vals)

        if eff_yticklabels is None and yformatter is not None:
            eff_y_formatter, fmt_y_obj = _extract_formatter_spec(yformatter)
            if eff_y_formatter is None and fmt_y_obj is not None:
                if eff_yticks is not None:
                    y_vals = [float(v) for v in eff_yticks]
                elif loc_y_obj is not None:
                    if eff_ylim is not None:
                        lo_y, hi_y = eff_ylim
                    else:
                        ax_lay = get_ax_layout()
                        by = (
                            ax_lay.get("y_bounds", [0.0, 1.0])
                            if ax_lay is not None
                            else [0.0, 1.0]
                        )
                        lo_y, hi_y = float(by[0]), float(by[1])
                    y_vals = [float(v) for v in loc_y_obj.tick_values(lo_y, hi_y)]
                else:
                    ax_lay = get_ax_layout()
                    maj = ((ax_lay or {}).get("y_ticks") or {}).get("major") or []
                    y_vals = [float(t["value"]) for t in maj]
                eff_yticklabels = fmt_y_obj.format_ticks(y_vals)

        if eff_xticks is not None and not isinstance(
            eff_xticks, (int, float, np.number)
        ):
            try:
                coerced_xt = [_mp_data.coerce_coord_scalar(v) for v in eff_xticks]
                eff_xticks = coerced_xt
                self._format_meta["xticks"] = coerced_xt
            except Exception:
                pass
        if eff_yticks is not None and not isinstance(
            eff_yticks, (int, float, np.number)
        ):
            try:
                coerced_yt = [_mp_data.coerce_coord_scalar(v) for v in eff_yticks]
                eff_yticks = coerced_yt
                self._format_meta["yticks"] = coerced_yt
            except Exception:
                pass
        if eff_xticklabels is not None:
            self._format_meta["xticklabels"] = list(eff_xticklabels)
        if eff_yticklabels is not None:
            self._format_meta["yticklabels"] = list(eff_yticklabels)

        # Handle scalar xticks/yticks (UltraPlot step shorthand like xticks=0.1)
        if isinstance(eff_xticks, (int, float, np.number)) and not isinstance(
            eff_xticks, bool
        ):
            step_x = float(eff_xticks)
            if step_x > 0.0 and eff_x_locator is None:
                eff_x_locator = {"kind": "multiple", "base": step_x}
            eff_xticks = None
        if isinstance(eff_yticks, (int, float, np.number)) and not isinstance(
            eff_yticks, bool
        ):
            step_y = float(eff_yticks)
            if step_y > 0.0 and eff_y_locator is None:
                eff_y_locator = {"kind": "multiple", "base": step_y}
            eff_yticks = None

        if hide_x_ticks and eff_xticks is None:
            eff_xticks = []
        if hide_y_ticks and eff_yticks is None:
            eff_yticks = []

        return {
            "eff_xticks": eff_xticks,
            "eff_yticks": eff_yticks,
            "eff_xticklabels": eff_xticklabels,
            "eff_yticklabels": eff_yticklabels,
            "eff_x_locator": eff_x_locator,
            "eff_y_locator": eff_y_locator,
            "eff_x_formatter": eff_x_formatter,
            "eff_y_formatter": eff_y_formatter,
        }

    def _format_cache_meta_and_normalize_limits(
        self,
        *,
        eff_title: str | None,
        eff_title_align: str | None,
        extra_titles: dict[str, str | None],
        xlabel: str | None,
        ylabel: str | None,
        xticklabelloc: Any,
        yticklabelloc: Any,
        xtickloc: Any,
        ytickloc: Any,
        eff_xlim: tuple[float, float] | None,
        eff_ylim: tuple[float, float] | None,
        ix: bool | None,
        iy: bool | None,
    ) -> tuple[
        tuple[float, float] | None,
        tuple[float, float] | None,
        bool | None,
        bool | None,
    ]:
        """Cache formatted labels/titles for Matplotlib getters and normalize inverted limits."""
        if eff_title is not None:
            self._format_meta["title"] = str(eff_title)
        if eff_title_align is not None:
            ta = str(eff_title_align).strip().lower()
            if ta in ("l", "left"):
                self._format_meta["title_align"] = "left"
            elif ta in ("r", "right"):
                self._format_meta["title_align"] = "right"
            elif ta in ("c", "center"):
                self._format_meta["title_align"] = "center"
        if xticklabelloc is not None:
            self._format_meta["xticklabelloc"] = xticklabelloc
        if yticklabelloc is not None:
            self._format_meta["yticklabelloc"] = yticklabelloc
        if xtickloc is not None:
            self._format_meta["xtickloc"] = xtickloc
        if ytickloc is not None:
            self._format_meta["ytickloc"] = ytickloc
        if extra_titles["ltitle"] is not None:
            self._format_meta["ltitle"] = str(extra_titles["ltitle"])
        if extra_titles["rtitle"] is not None:
            self._format_meta["rtitle"] = str(extra_titles["rtitle"])
        if xlabel is not None:
            self._format_meta["xlabel"] = str(xlabel)
        if ylabel is not None:
            self._format_meta["ylabel"] = str(ylabel)

        if eff_xlim is not None:
            lo_x_lim, hi_x_lim = eff_xlim
            if (
                math.isfinite(lo_x_lim)
                and math.isfinite(hi_x_lim)
                and lo_x_lim > hi_x_lim
            ):
                eff_xlim = (hi_x_lim, lo_x_lim)
                if ix is None:
                    ix = True
                    self._invert_x = True
                    self._auto_inverted_x = True
            elif (
                math.isfinite(lo_x_lim)
                and math.isfinite(hi_x_lim)
                and lo_x_lim < hi_x_lim
                and ix is None
            ):
                ix = False
                self._invert_x = False
                self._auto_inverted_x = False
                self._user_invert_x = False
            self._format_meta["xlim"] = eff_xlim
            self._user_xlim = True

        if eff_ylim is not None:
            lo_y_lim, hi_y_lim = eff_ylim
            if (
                math.isfinite(lo_y_lim)
                and math.isfinite(hi_y_lim)
                and lo_y_lim > hi_y_lim
            ):
                eff_ylim = (hi_y_lim, lo_y_lim)
                if iy is None:
                    iy = True
                    self._invert_y = True
                    self._auto_inverted_y = True
            elif (
                math.isfinite(lo_y_lim)
                and math.isfinite(hi_y_lim)
                and lo_y_lim < hi_y_lim
                and iy is None
            ):
                iy = False
                self._invert_y = False
                self._auto_inverted_y = False
                self._user_invert_y = False
            self._format_meta["ylim"] = eff_ylim
            self._user_ylim = True

        return eff_xlim, eff_ylim, ix, iy

    def _format_resolve_extra_styles_and_theme(
        self,
        *,
        facecolor: str | None,
        eff_axes_lw_pt: float | None,
        eff_lw_pt: float | None,
        extra_format_kwargs: dict[str, Any],
    ) -> dict[str, Any]:
        """Apply theme/text-mode overrides and coerce extra color/pad/width styling kwargs."""
        eff_facecolor = _coerce_single_color(
            facecolor if facecolor is not None else extra_format_kwargs.get("fc")
        )
        if eff_facecolor is not None:
            self._facecolor = str(eff_facecolor)

        eff_label_pad = _coerce_unit_pt(extra_format_kwargs.get("labelpad"))
        eff_label_pad_x = _coerce_unit_pt(extra_format_kwargs.get("xlabelpad"))
        if eff_label_pad_x is None:
            eff_label_pad_x = eff_label_pad
        eff_label_pad_y = _coerce_unit_pt(extra_format_kwargs.get("ylabelpad"))
        if eff_label_pad_y is None:
            eff_label_pad_y = eff_label_pad

        eff_tick_color = _coerce_single_color(extra_format_kwargs.get("tickcolor"))
        eff_xtick_color = _coerce_single_color(extra_format_kwargs.get("xtickcolor"))
        if eff_xtick_color is None:
            eff_xtick_color = eff_tick_color
        eff_ytick_color = _coerce_single_color(extra_format_kwargs.get("ytickcolor"))
        if eff_ytick_color is None:
            eff_ytick_color = eff_tick_color

        eff_ticklabel_color = _coerce_single_color(
            extra_format_kwargs.get("ticklabelcolor")
        )
        eff_xticklabel_color = _coerce_single_color(
            extra_format_kwargs.get("xticklabelcolor")
        )
        if eff_xticklabel_color is None:
            eff_xticklabel_color = eff_ticklabel_color
        eff_yticklabel_color = _coerce_single_color(
            extra_format_kwargs.get("yticklabelcolor")
        )
        if eff_yticklabel_color is None:
            eff_yticklabel_color = eff_ticklabel_color

        eff_spine_lw_raw = (
            eff_axes_lw_pt
            if eff_axes_lw_pt is not None
            else (
                eff_lw_pt
                if eff_lw_pt is not None
                else _coerce_unit_pt(extra_format_kwargs.get("lw"))
            )
        )
        eff_spine_lw = (
            eff_spine_lw_raw
            if (eff_spine_lw_raw is not None and eff_spine_lw_raw > 0.0)
            else None
        )

        ax_theme_ov: dict[str, Any] = {}
        if extra_format_kwargs.get("titlesize") is not None:
            ts_pt = _coerce_fontsize_pt(extra_format_kwargs.get("titlesize"))
            if ts_pt is not None:
                ax_theme_ov["title_size"] = ts_pt
        if extra_format_kwargs.get("abcweight") is not None:
            ax_theme_ov["abc_weight"] = str(extra_format_kwargs.get("abcweight"))
        if extra_format_kwargs.get("suptitlesize") is not None:
            sts_pt = _coerce_fontsize_pt(extra_format_kwargs.get("suptitlesize"))
            if sts_pt is not None:
                ax_theme_ov["suptitle_size"] = sts_pt
        if extra_format_kwargs.get("suptitleweight") is not None:
            ax_theme_ov["suptitle_weight"] = str(
                extra_format_kwargs.get("suptitleweight")
            )
        if extra_format_kwargs.get("suptitlepad") is not None:
            stp_pt = _coerce_unit_pt(extra_format_kwargs.get("suptitlepad"))
            if stp_pt is not None:
                ax_theme_ov["suptitle_pad"] = stp_pt
        if ax_theme_ov:
            self._handle.set_theme_override(ax_theme_ov)

        if extra_format_kwargs.get("text_mode") is not None:
            tm = extra_format_kwargs.get("text_mode")
            if self._figure is not None:
                self._figure.set_text_mode(tm)
            else:
                self._handle.set_text_mode(str(tm))
        if extra_format_kwargs.get("typst_preamble") is not None:
            tp = extra_format_kwargs.get("typst_preamble")
            if self._figure is not None:
                self._figure.set_typst_preamble(tp)
            else:
                self._handle.set_typst_preamble(None if tp is None else str(tp))

        eff_grid_color = (
            _coerce_single_color(extra_format_kwargs.get("gridcolor"))
            if extra_format_kwargs.get("gridcolor") is not None
            else None
        )
        return {
            "eff_facecolor": eff_facecolor,
            "eff_grid_ls": extra_format_kwargs.get("gridlinestyle"),
            "eff_grid_lw": extra_format_kwargs.get("gridlinewidth"),
            "eff_grid_alpha": extra_format_kwargs.get("gridalpha"),
            "eff_grid_color": eff_grid_color,
            "eff_title_weight": extra_format_kwargs.get("titleweight"),
            "eff_title_color": _coerce_single_color(
                extra_format_kwargs.get("titlecolor")
            ),
            "eff_label_pad_x": eff_label_pad_x,
            "eff_label_pad_y": eff_label_pad_y,
            "eff_abc_size": _coerce_fontsize_pt(extra_format_kwargs.get("abcsize")),
            "eff_abc_color": _coerce_single_color(extra_format_kwargs.get("abccolor")),
            "eff_xtick_color": eff_xtick_color,
            "eff_ytick_color": eff_ytick_color,
            "eff_xticklabel_color": eff_xticklabel_color,
            "eff_yticklabel_color": eff_yticklabel_color,
            "eff_edgecolor": _coerce_single_color(extra_format_kwargs.get("edgecolor")),
            "eff_spine_lw": eff_spine_lw,
        }

    def format(
        self,
        *,
        title: str | None = None,
        centertitle: str | None = None,
        title_align: str | None = None,
        titleloc: str | None = None,
        titleabove: bool | None = None,
        ltitle: str | None = None,
        lefttitle: str | None = None,
        rtitle: str | None = None,
        righttitle: str | None = None,
        ultitle: str | None = None,
        upperlefttitle: str | None = None,
        uctitle: str | None = None,
        uppercentertitle: str | None = None,
        urtitle: str | None = None,
        upperrighttitle: str | None = None,
        lltitle: str | None = None,
        lowerlefttitle: str | None = None,
        lctitle: str | None = None,
        lowercentertitle: str | None = None,
        lrtitle: str | None = None,
        lowerrighttitle: str | None = None,
        xlabel: str | None = None,
        ylabel: str | None = None,
        zlabel: str | None = None,
        xlim: tuple[float, float] | None = None,
        ylim: tuple[float, float] | None = None,
        zlim: tuple[float, float] | None = None,
        xmin: float | None = None,
        xmax: float | None = None,
        ymin: float | None = None,
        ymax: float | None = None,
        xbounds: tuple[float, float] | None = None,
        ybounds: tuple[float, float] | None = None,
        inbounds: bool | None = None,
        xscale: Any = None,
        yscale: Any = None,
        zscale: Any = None,
        grid: bool | None = None,
        xgrid: bool | None = None,
        ygrid: bool | None = None,
        minor: bool | None = None,
        xminor: bool | None = None,
        yminor: bool | None = None,
        gridminor: bool | None = None,
        xgridminor: bool | None = None,
        ygridminor: bool | None = None,
        tickminor: bool | None = None,
        xtickminor: bool | None = None,
        ytickminor: bool | None = None,
        spines: Any = None,
        xrotation: float | None = None,
        yrotation: float | None = None,
        tick_rotation_x: float | None = None,
        tick_rotation_y: float | None = None,
        xloc: Any = None,
        yloc: Any = None,
        xtickloc: Any = None,
        ytickloc: Any = None,
        xticklabelloc: Any = None,
        yticklabelloc: Any = None,
        ticklabelloc: Any = None,
        tickdir: str | None = None,
        xtickdir: str | None = None,
        ytickdir: str | None = None,
        tickdirection: str | None = None,
        xtickdirection: str | None = None,
        ytickdirection: str | None = None,
        ticklen: float | str | None = None,
        xticklen: float | str | None = None,
        yticklen: float | str | None = None,
        tickminorlen: float | str | None = None,
        xtickminorlen: float | str | None = None,
        ytickminorlen: float | str | None = None,
        ticklenratio: float | None = None,
        xticklenratio: float | None = None,
        yticklenratio: float | None = None,
        tickwidth: float | str | None = None,
        xtickwidth: float | str | None = None,
        ytickwidth: float | str | None = None,
        linewidth: float | str | None = None,
        titlepad: float | str | None = None,
        abcpad: float | str | None = None,
        titleborder: bool | None = None,
        titlebbox: bool | None = None,
        abcborder: bool | None = None,
        abcbbox: bool | None = None,
        xspineloc: Any = None,
        yspineloc: Any = None,
        fontsize: float | str | None = None,
        labelsize: float | str | None = None,
        xlabelsize: float | str | None = None,
        ylabelsize: float | str | None = None,
        xlabelrotation: float | str | None = None,
        ylabelrotation: float | str | None = None,
        labelweight: str | None = None,
        labelcolor: str | None = None,
        xlabelcolor: str | None = None,
        ylabelcolor: str | None = None,
        color: str | None = None,
        xcolor: str | None = None,
        ycolor: str | None = None,
        ticklabelsize: float | str | None = None,
        xticklabelsize: float | str | None = None,
        yticklabelsize: float | str | None = None,
        abc: bool | str | None = None,
        abcloc: str | None = None,
        aspect: Any = None,
        xticks: Any = None,
        yticks: Any = None,
        xticklabels: Sequence[str] | None = None,
        yticklabels: Sequence[str] | None = None,
        xlocator: Any = None,
        ylocator: Any = None,
        xminorlocator: Any = None,
        yminorlocator: Any = None,
        xformatter: Any = None,
        yformatter: Any = None,
        facecolor: str | None = None,
        margin: float | None = None,
        xmargin: float | None = None,
        ymargin: float | None = None,
        cycle: Any = None,
        xreverse: bool | None = None,
        invert_x: bool | None = None,
        yreverse: bool | None = None,
        invert_y: bool | None = None,
        norm: Any = None,
        color_norm: Any = None,
        hatch: str | None = None,
        # Polar / Taylor convenience kwargs
        rlim: tuple[float, float] | None = None,
        rmin: float | None = None,
        rmax: float | None = None,
        r0: float | None = None,
        rlines: Any = None,
        rlabelpos: float | None = None,
        rborder: bool | None = None,
        rscale: str | None = None,
        theta0: float | str | None = None,
        thetadir: float | int | str | None = None,
        thetalim: tuple[float, float] | None = None,
        thetamin: float | None = None,
        thetamax: float | None = None,
        thetalines: Any = None,
        theta_step_deg: float | None = None,
        rgrid: bool | None = None,
        thetagrid: bool | None = None,
        rlabel: str | None = None,
        tlabel: str | None = None,
        llabel: str | None = None,
        alabel: str | None = None,
        blabel: str | None = None,
        clabel: str | None = None,
        thetalabel: str | None = None,
        corrlabel: str | None = None,
        thetaunit: str | None = None,
        quadrant: int | str | None = None,
        corrlocator: Any = None,
        corr_ticks: Sequence[float] | None = None,
        ref_std: float | None = None,
        refstd: float | None = None,
        show_rmsd: bool | None = None,
        # Geo convenience kwargs
        lon0: float | None = None,
        center_lon: float | None = None,
        lonlim: tuple[float, float] | None = None,
        latlim: tuple[float, float] | None = None,
        boundinglat: float | None = None,
        extent: Sequence[float] | None = None,
        lonlines: Any = None,
        lon_step: float | None = None,
        latlines: Any = None,
        lat_step: float | None = None,
        lonlocator: Any = None,
        latlocator: Any = None,
        lonminorlocator: Any = None,
        latminorlocator: Any = None,
        lonformatter: Any = None,
        latformatter: Any = None,
        lonticklen: float | str | None = None,
        latticklen: float | str | None = None,
        inlinelabels: bool | None = None,
        coast: bool | None = None,
        borders: bool | None = None,
        innerborders: bool | str | None = None,
        rivers: bool | None = None,
        lakes: bool | None = None,
        land: Any = None,
        landcolor: str | None = None,
        ocean: Any = None,
        oceancolor: str | None = None,
        coastcolor: str | None = None,
        bordercolor: str | None = None,
        innerborderscolor: str | None = None,
        rivercolor: str | None = None,
        lakecolor: str | None = None,
        longrid: bool | None = None,
        latgrid: bool | None = None,
        geogridminor: bool | None = None,
        labels: Any = None,
        lonlabels: Any = None,
        latlabels: Any = None,
        rotate_labels: bool | None = None,
        rotatelabels: bool | None = None,
        dms: bool | None = None,
        round: bool | None = None,
        round_boundary: bool | None = None,
        basemap: BasemapName | str | None = None,
        **extra_format_kwargs: Unpack[AxesExtraFormatKwargs],
    ) -> Axes:
        """Configure axes titles, limits, scales, ticks, grids, spines, and map features.

        Parameters
        ----------
        title, ltitle, rtitle, ultitle, urtitle : str, optional
            Outer or inset subplot titles.
        xlabel, ylabel, xlim, ylim, xbounds, ybounds : Any, optional
            Axis labels, data limits, and spine bounds.
        xscale, yscale : str or Scale, optional
            Axis scale (``"linear"``, ``"log"``, ``"symlog"``, ``"logit"``, …).
        xlocator, ylocator, xformatter, yformatter : Any, optional
            Tick locators and formatters (or shorthands like ``xlocator=0.5``, ``xformatter="%.1f"``).
        grid, gridminor, spines, facecolor, aspect : Any, optional
            Gridlines, spine visibility, background color, and aspect ratio.
        coast, borders, land, ocean, lonlim, latlim, labels, basemap : Any, optional
            Geographic map overlays, curated basemap presets, and graticule controls on geo projections.

        Returns
        -------
        Axes
            This axes for chaining.

        Example
        -------
        >>> fig, ax = plt.subplots(); ax.plot(x, y)
        >>> ax.format(title="Signal", xlabel="Time (s)", xlim=(0, 10), grid=True)
        """
        extra_kw: dict[str, Any] = dict(extra_format_kwargs)
        self._format_record_extra_meta(
            titleabove=titleabove,
            abcpad=abcpad,
            labelweight=labelweight,
            inlinelabels=inlinelabels,
            lonticklen=lonticklen,
            latticklen=latticklen,
            lonminorlocator=lonminorlocator,
            latminorlocator=latminorlocator,
            lonformatter=lonformatter,
            latformatter=latformatter,
            xminorlocator=xminorlocator,
            yminorlocator=yminorlocator,
            extra_format_kwargs=extra_kw,
        )

        eff_title, eff_title_align, extra_titles, eff_abc = (
            self._format_resolve_titles_and_abc(
                title=title,
                centertitle=centertitle,
                title_align=title_align,
                titleloc=titleloc,
                ltitle=ltitle,
                lefttitle=lefttitle,
                rtitle=rtitle,
                righttitle=righttitle,
                ultitle=ultitle,
                upperlefttitle=upperlefttitle,
                uctitle=uctitle,
                uppercentertitle=uppercentertitle,
                urtitle=urtitle,
                upperrighttitle=upperrighttitle,
                lltitle=lltitle,
                lowerlefttitle=lowerlefttitle,
                lctitle=lctitle,
                lowercentertitle=lowercentertitle,
                lrtitle=lrtitle,
                lowerrighttitle=lowerrighttitle,
                abc=abc,
                extra_format_kwargs=extra_kw,
            )
        )

        spine_info = self._format_resolve_spines_and_tick_locs(
            spines=spines,
            xloc=xloc,
            yloc=yloc,
            xspineloc=xspineloc,
            yspineloc=yspineloc,
            xtickloc=xtickloc,
            ytickloc=ytickloc,
            xticklabelloc=xticklabelloc,
            yticklabelloc=yticklabelloc,
            ticklabelloc=ticklabelloc,
        )

        style_info = self._format_resolve_tick_and_grid_style(
            spines=spine_info["spines"],
            tickdir=tickdir,
            xtickdir=xtickdir,
            ytickdir=ytickdir,
            tickdirection=tickdirection,
            xtickdirection=xtickdirection,
            ytickdirection=ytickdirection,
            ticklen=ticklen,
            xticklen=xticklen,
            yticklen=yticklen,
            tickminorlen=tickminorlen,
            xtickminorlen=xtickminorlen,
            ytickminorlen=ytickminorlen,
            ticklenratio=ticklenratio,
            xticklenratio=xticklenratio,
            yticklenratio=yticklenratio,
            tickwidth=tickwidth,
            xtickwidth=xtickwidth,
            ytickwidth=ytickwidth,
            linewidth=linewidth,
            fontsize=fontsize,
            labelsize=labelsize,
            ticklabelsize=ticklabelsize,
            grid=grid,
            xgrid=xgrid,
            ygrid=ygrid,
            minor=minor,
            xminor=xminor,
            yminor=yminor,
            gridminor=gridminor,
            xgridminor=xgridminor,
            ygridminor=ygridminor,
            tickminor=tickminor,
            xtickminor=xtickminor,
            ytickminor=ytickminor,
            thetagrid=thetagrid,
            rgrid=rgrid,
            extra_format_kwargs=extra_kw,
        )

        if aspect is not None:
            self._user_aspect = True
        rot_x = tick_rotation_x if tick_rotation_x is not None else xrotation
        rot_y = tick_rotation_y if tick_rotation_y is not None else yrotation
        if rot_y is not None:
            self._yrotation = float(rot_y)
        marg_x = xmargin if xmargin is not None else margin
        marg_y = ymargin if ymargin is not None else margin
        resolved_norm = _unwrap_plotato_spec(
            color_norm if color_norm is not None else norm
        )
        resolved_cycle = resolve_cycle_spec(cycle)

        # Lazy layout lookup only when needed for partial xlim/ylim, xmin/xmax/ymin/ymax, or fallback locator/formatter
        cached_layout: dict[str, Any] | None = None

        def _get_ax_layout() -> dict[str, Any] | None:
            nonlocal cached_layout
            if cached_layout is None:
                try:
                    full_layout = json.loads(self._handle.layout_json())
                    cached_layout = _find_axes_layout_entry(full_layout, self._id)
                except Exception:
                    return None
            return cached_layout

        scale_info = self._format_resolve_scales_and_limits(
            xlim=xlim,
            ylim=ylim,
            xmin=xmin,
            xmax=xmax,
            ymin=ymin,
            ymax=ymax,
            xbounds=xbounds,
            ybounds=ybounds,
            xscale=xscale,
            yscale=yscale,
            zscale=zscale,
            xreverse=xreverse,
            invert_x=invert_x,
            yreverse=yreverse,
            invert_y=invert_y,
            get_ax_layout=_get_ax_layout,
        )

        eff_xlim, eff_ylim = self._format_apply_projection_kwargs(
            rlim=rlim,
            rmin=rmin,
            rmax=rmax,
            r0=r0,
            rlabelpos=rlabelpos,
            rborder=rborder,
            rscale=rscale,
            theta0=theta0,
            thetadir=thetadir,
            thetalim=thetalim,
            thetamin=thetamin,
            thetamax=thetamax,
            thetalines=thetalines,
            theta_step_deg=theta_step_deg,
            rlabel=rlabel,
            tlabel=tlabel,
            llabel=llabel,
            alabel=alabel,
            blabel=blabel,
            clabel=clabel,
            thetalabel=thetalabel,
            corrlabel=corrlabel,
            thetaunit=thetaunit,
            quadrant=quadrant,
            corrlocator=corrlocator,
            corr_ticks=corr_ticks,
            ref_std=ref_std,
            refstd=refstd,
            show_rmsd=show_rmsd,
            lon0=lon0,
            center_lon=center_lon,
            lonlim=lonlim,
            latlim=latlim,
            boundinglat=boundinglat,
            extent=extent,
            lonlines=lonlines,
            lon_step=lon_step,
            latlines=latlines,
            lat_step=lat_step,
            lonlocator=lonlocator,
            latlocator=latlocator,
            coast=coast,
            borders=borders,
            innerborders=innerborders,
            rivers=rivers,
            lakes=lakes,
            land=land,
            landcolor=landcolor,
            ocean=ocean,
            oceancolor=oceancolor,
            coastcolor=coastcolor,
            bordercolor=bordercolor,
            innerborderscolor=innerborderscolor,
            rivercolor=rivercolor,
            lakecolor=lakecolor,
            longrid=longrid,
            latgrid=latgrid,
            geogridminor=geogridminor,
            gridminor=gridminor,
            labels=labels,
            lonlabels=lonlabels,
            latlabels=latlabels,
            rotate_labels=rotate_labels,
            rotatelabels=rotatelabels,
            dms=dms,
            round=round,
            round_boundary=round_boundary,
            basemap=basemap,
            eff_xlim=scale_info["eff_xlim"],
            eff_ylim=scale_info["eff_ylim"],
            extra_format_kwargs=extra_kw,
        )

        eff_xlim, eff_ylim, ix, iy = self._format_cache_meta_and_normalize_limits(
            eff_title=eff_title,
            eff_title_align=eff_title_align,
            extra_titles=extra_titles,
            xlabel=xlabel,
            ylabel=ylabel,
            xticklabelloc=xticklabelloc,
            yticklabelloc=yticklabelloc,
            xtickloc=xtickloc,
            ytickloc=ytickloc,
            eff_xlim=eff_xlim,
            eff_ylim=eff_ylim,
            ix=scale_info["ix"],
            iy=scale_info["iy"],
        )

        tick_info = self._format_resolve_ticks_locators_formatters(
            xticks=xticks,
            yticks=yticks,
            xticklabels=xticklabels,
            yticklabels=yticklabels,
            xlocator=xlocator,
            ylocator=ylocator,
            xformatter=xformatter,
            yformatter=yformatter,
            rlines=rlines,
            rlim=rlim,
            rmax=rmax,
            eff_xlim=eff_xlim,
            eff_ylim=eff_ylim,
            hide_x_ticks=spine_info["hide_x_ticks"],
            hide_y_ticks=spine_info["hide_y_ticks"],
            get_ax_layout=_get_ax_layout,
        )

        extra_styles = self._format_resolve_extra_styles_and_theme(
            facecolor=facecolor,
            eff_axes_lw_pt=style_info["eff_axes_lw_pt"],
            eff_lw_pt=style_info["eff_lw_pt"],
            extra_format_kwargs=extra_kw,
        )

        eff_labelsize = style_info["eff_labelsize"]
        eff_ticklabelsize = style_info["eff_ticklabelsize"]
        eff_grid_ls = extra_styles["eff_grid_ls"]
        eff_grid_lw = extra_styles["eff_grid_lw"]
        eff_grid_alpha = extra_styles["eff_grid_alpha"]
        eff_title_weight = extra_styles["eff_title_weight"]
        eff_edgecolor = extra_styles["eff_edgecolor"]

        fmt_call_kw: dict[str, Any] = dict(
            title=eff_title,
            title_align=eff_title_align,
            xlabel=xlabel,
            ylabel=ylabel,
            zlabel=zlabel,
            xlim=eff_xlim,
            ylim=eff_ylim,
            zlim=(float(zlim[0]), float(zlim[1])) if zlim is not None else None,
            xscale=scale_info["resolved_xscale"],
            yscale=scale_info["resolved_yscale"],
            zscale=scale_info["resolved_zscale"],
            invert_x=ix,
            invert_y=iy,
            aspect=aspect,
            grid_x=bool(style_info["gx"]) if style_info["gx"] is not None else None,
            grid_y=bool(style_info["gy"]) if style_info["gy"] is not None else None,
            minor_ticks_x=(
                bool(style_info["mx"]) if style_info["mx"] is not None else None
            ),
            minor_ticks_y=(
                bool(style_info["my"]) if style_info["my"] is not None else None
            ),
            spines=style_info["spines"],
            xticks=tick_info["eff_xticks"],
            yticks=tick_info["eff_yticks"],
            xticklabels=tick_info["eff_xticklabels"],
            yticklabels=tick_info["eff_yticklabels"],
            tick_rotation_x=float(rot_x) if rot_x is not None else None,
            facecolor=extra_styles["eff_facecolor"],
            margin_x=float(marg_x) if marg_x is not None else None,
            margin_y=float(marg_y) if marg_y is not None else None,
            cycle=resolved_cycle,
            color_norm=resolved_norm,
            hatch=_normalize_hatch(hatch),
            grid_minor_x=style_info["gmx"],
            grid_minor_y=style_info["gmy"],
            tick_rotation_y=float(rot_y) if rot_y is not None else None,
            x_tick_loc=spine_info["rust_x_tick_loc"],
            y_tick_loc=spine_info["rust_y_tick_loc"],
            xtick_loc=spine_info["rust_xtick_loc"],
            ytick_loc=spine_info["rust_ytick_loc"],
            xtick_label_loc=spine_info["rust_xtick_label_loc"],
            ytick_label_loc=spine_info["rust_ytick_label_loc"],
            tick_dir_x=style_info["eff_xtickdir"],
            tick_dir_y=style_info["eff_ytickdir"],
            x_bounds=scale_info["eff_xbounds"],
            y_bounds=scale_info["eff_ybounds"],
            inbounds=bool(inbounds) if inbounds is not None else None,
            x_spine_loc=spine_info["rust_x_spine_loc"],
            y_spine_loc=spine_info["rust_y_spine_loc"],
            xlabel_size=_coerce_unit_pt(
                xlabelsize if xlabelsize is not None else eff_labelsize
            ),
            ylabel_size=_coerce_unit_pt(
                ylabelsize if ylabelsize is not None else eff_labelsize
            ),
            xlabel_color=xlabelcolor if xlabelcolor is not None else labelcolor,
            ylabel_color=ylabelcolor if ylabelcolor is not None else labelcolor,
            xlabel_rotation=(
                _coerce_mpl_rotation_to_svg_deg(
                    xlabelrotation
                    if xlabelrotation is not None
                    else extra_kw.get("xlabel_rotation")
                )
                if (
                    xlabelrotation is not None
                    or extra_kw.get("xlabel_rotation") is not None
                )
                else None
            ),
            ylabel_rotation=(
                _coerce_mpl_rotation_to_svg_deg(
                    ylabelrotation
                    if ylabelrotation is not None
                    else extra_kw.get("ylabel_rotation")
                )
                if (
                    ylabelrotation is not None
                    or extra_kw.get("ylabel_rotation") is not None
                )
                else None
            ),
            tick_label_size_x=_coerce_unit_pt(
                xticklabelsize if xticklabelsize is not None else eff_ticklabelsize
            ),
            tick_label_size_y=_coerce_unit_pt(
                yticklabelsize if yticklabelsize is not None else eff_ticklabelsize
            ),
            abc=eff_abc,
            abcloc=abcloc,
            x_locator=tick_info["eff_x_locator"],
            y_locator=tick_info["eff_y_locator"],
            x_formatter=tick_info["eff_x_formatter"],
            y_formatter=tick_info["eff_y_formatter"],
            x_color=xcolor if xcolor is not None else color,
            y_color=ycolor if ycolor is not None else color,
            xtick_len_pt=style_info["eff_xticklen"],
            ytick_len_pt=style_info["eff_yticklen"],
            xtick_minor_len_pt=style_info["eff_xtickminorlen"],
            ytick_minor_len_pt=style_info["eff_ytickminorlen"],
            xtick_width_pt=style_info["eff_xtickwidth"],
            ytick_width_pt=style_info["eff_ytickwidth"],
            title_pad_pt=_coerce_unit_pt(titlepad),
            title_above=bool(titleabove) if titleabove is not None else None,
            title_border=bool(titleborder) if titleborder is not None else None,
            title_bbox=bool(titlebbox) if titlebbox is not None else None,
            abc_border=bool(abcborder) if abcborder is not None else None,
            abc_bbox=bool(abcbbox) if abcbbox is not None else None,
            grid_linestyle=str(eff_grid_ls) if eff_grid_ls is not None else None,
            grid_linewidth=float(eff_grid_lw) if eff_grid_lw is not None else None,
            grid_alpha=float(eff_grid_alpha) if eff_grid_alpha is not None else None,
            grid_color_x=extra_styles["eff_grid_color"],
            grid_color_y=extra_styles["eff_grid_color"],
            title_weight=(
                str(eff_title_weight) if eff_title_weight is not None else None
            ),
            title_color=extra_styles["eff_title_color"],
            label_pad_x=extra_styles["eff_label_pad_x"],
            label_pad_y=extra_styles["eff_label_pad_y"],
            abc_size=extra_styles["eff_abc_size"],
            abc_color=extra_styles["eff_abc_color"],
            spine_linewidth=extra_styles["eff_spine_lw"],
            spine_color_bottom=eff_edgecolor,
            spine_color_top=eff_edgecolor,
            spine_color_left=eff_edgecolor,
            spine_color_right=eff_edgecolor,
            tick_color_x=extra_styles["eff_xtick_color"],
            tick_color_y=extra_styles["eff_ytick_color"],
            tick_label_color_x=extra_styles["eff_xticklabel_color"],
            tick_label_color_y=extra_styles["eff_yticklabel_color"],
        )
        self._handle.format_axes(self._id, **fmt_call_kw)
        if resolved_norm is not None:
            self._record_color_norm_kind(resolved_norm)

        for oside, afrac, opt in spine_info["pending_spine_offsets"]:
            self._handle.set_spine_offset(
                self._id,
                oside,
                axes_frac=afrac,
                outward_pt=opt,
            )

        if (eff_xlim is not None or eff_ylim is not None) and self._data_insets:
            self._update_data_insets()
        if self._datashade_layers and (
            eff_xlim is not None
            or eff_ylim is not None
            or fmt_call_kw.get("xscale") is not None
            or fmt_call_kw.get("yscale") is not None
        ):
            self._refresh_datashade_layers()

        if any(t is not None for t in extra_titles.values()):
            self._handle.set_axes_extra_titles(
                self._id,
                ltitle=extra_titles["ltitle"],
                rtitle=extra_titles["rtitle"],
                ultitle=extra_titles["ultitle"],
                uctitle=extra_titles["uctitle"],
                urtitle=extra_titles["urtitle"],
                lltitle=extra_titles["lltitle"],
                lctitle=extra_titles["lctitle"],
                lrtitle=extra_titles["lrtitle"],
            )
        return self

    def set_title(
        self,
        label: str,
        loc: str | None = None,
        align: str | None = None,
        *,
        fontweight: str | None = None,
        weight: str | None = None,
        color: str | None = None,
        fontsize: float | str | None = None,
        size: float | str | None = None,
        pad: float | str | None = None,
        **kwargs: Any,
    ) -> Axes:
        eff_loc_raw = align if align is not None else loc
        loc_key = (
            str(eff_loc_raw).strip().lower() if eff_loc_raw is not None else "center"
        )
        eff_wt = fontweight if fontweight is not None else weight
        eff_fs = fontsize if fontsize is not None else size
        if eff_fs is not None:
            fs_pt = _coerce_fontsize_pt(eff_fs)
            if fs_pt is not None:
                self._handle.set_theme_override({"title_size": fs_pt})
        style_kw: dict[str, Any] = {}
        if eff_wt is not None:
            style_kw["title_weight"] = str(eff_wt)
        if color is not None:
            style_kw["title_color"] = _coerce_single_color(color) or str(color)
        if pad is not None:
            style_kw["title_pad_pt"] = _coerce_unit_pt(pad)

        if loc_key in ("l", "left"):
            self._format_meta["ltitle"] = str(label)
            self._handle.set_axes_extra_titles(self._id, ltitle=str(label))
            if style_kw:
                self._handle.format_axes(self._id, **style_kw)
        elif loc_key in ("r", "right"):
            self._format_meta["rtitle"] = str(label)
            self._handle.set_axes_extra_titles(self._id, rtitle=str(label))
            if style_kw:
                self._handle.format_axes(self._id, **style_kw)
        elif loc_key in ("c", "center"):
            self._format_meta["title"] = str(label)
            self._format_meta["title_align"] = "center"
            self._handle.format_axes(
                self._id, title=str(label), title_align="center", **style_kw
            )
        else:
            raise ValueError(
                f"title loc must be 'left', 'center', or 'right', got {eff_loc_raw!r}"
            )
        return self

    def get_title(self, loc: str | None = None) -> str:
        if loc is not None:
            lk = str(loc).strip().lower()
            if lk in ("l", "left"):
                return str(self._format_meta.get("ltitle", ""))
            if lk in ("r", "right"):
                return str(self._format_meta.get("rtitle", ""))
            if lk in ("c", "center"):
                return str(self._format_meta.get("title", ""))
            raise ValueError(
                f"title loc must be 'left', 'center', or 'right', got {loc!r}"
            )
        return str(self._format_meta.get("title", ""))

    def set_xlabel(
        self,
        xlabel: str,
        *,
        visible: bool | None = None,
        x: float | None = None,
        fontsize: float | str | None = None,
        size: float | str | None = None,
        color: str | None = None,
        rotation: float | str | None = None,
        **kwargs: Any,
    ) -> Axes:
        self._format_meta["xlabel"] = str(xlabel)
        if visible is not None:
            self._xlabel_visible = bool(visible)
        fmt_kw: dict[str, Any] = {"xlabel": xlabel}
        if x is not None:
            fmt_kw["xlabel_pos"] = float(x)
        eff_fs = fontsize if fontsize is not None else size
        if eff_fs is not None:
            fmt_kw["xlabel_size"] = _coerce_fontsize_pt(eff_fs)
        if color is not None:
            fmt_kw["xlabel_color"] = _coerce_single_color(color) or str(color)
        if rotation is not None:
            fmt_kw["xlabel_rotation"] = _coerce_mpl_rotation_to_svg_deg(rotation)
        if kwargs.get("labelpad") is not None:
            fmt_kw["label_pad_x"] = _coerce_unit_pt(kwargs["labelpad"])
        self._handle.format_axes(self._id, **fmt_kw)
        return self

    def get_xlabel(self) -> str:
        return str(self._format_meta.get("xlabel", ""))

    def set_ylabel(
        self,
        ylabel: str,
        *,
        visible: bool | None = None,
        y: float | None = None,
        fontsize: float | str | None = None,
        size: float | str | None = None,
        color: str | None = None,
        rotation: float | str | None = None,
        **kwargs: Any,
    ) -> Axes:
        self._format_meta["ylabel"] = str(ylabel)
        if visible is not None:
            self._ylabel_visible = bool(visible)
        fmt_kw: dict[str, Any] = {"ylabel": ylabel}
        if y is not None:
            fmt_kw["ylabel_pos"] = float(y)
        eff_fs = fontsize if fontsize is not None else size
        if eff_fs is not None:
            fmt_kw["ylabel_size"] = _coerce_fontsize_pt(eff_fs)
        if color is not None:
            fmt_kw["ylabel_color"] = _coerce_single_color(color) or str(color)
        if rotation is not None:
            fmt_kw["ylabel_rotation"] = _coerce_mpl_rotation_to_svg_deg(rotation)
        if kwargs.get("labelpad") is not None:
            fmt_kw["label_pad_y"] = _coerce_unit_pt(kwargs["labelpad"])
        self._handle.format_axes(self._id, **fmt_kw)
        return self

    def get_ylabel(self) -> str:
        return str(self._format_meta.get("ylabel", ""))

    def set_zlabel(self, zlabel: str) -> Axes:
        self._format_meta["zlabel"] = str(zlabel)
        self._handle.format_axes(self._id, zlabel=zlabel)
        return self

    def _project_ternary(self, t: Any, l: Any, r: Any) -> tuple[np.ndarray, np.ndarray]:
        """Project barycentric `(t, l, r)` simplex coordinates onto 2D equilateral triangle `(x, y)`."""
        from .ternary import barycentric_to_cartesian

        scale = float(self._ternary_cfg.get("scale", 1.0))
        return barycentric_to_cartesian(t, l, r, scale=scale)

    def set_tlabel(
        self, label: str, *, color: str | None = None, fontsize: float = 9.5
    ) -> Axes:
        """Set the top-vertex label on a ternary axes (`proj='ternary'`)."""
        from .ternary import set_ternary_label

        self._format_meta["tlabel"] = str(label)
        set_ternary_label(self, "t", label, color=color, fontsize=fontsize)
        return self

    def set_llabel(
        self, label: str, *, color: str | None = None, fontsize: float = 9.5
    ) -> Axes:
        """Set the bottom-left vertex label on a ternary axes (`proj='ternary'`)."""
        from .ternary import set_ternary_label

        self._format_meta["llabel"] = str(label)
        set_ternary_label(self, "l", label, color=color, fontsize=fontsize)
        return self

    def set_rlabel(
        self, label: str, *, color: str | None = None, fontsize: float = 9.5
    ) -> Axes:
        """Set the bottom-right vertex label on a ternary axes (`proj='ternary'`)."""
        from .ternary import set_ternary_label

        self._format_meta["rlabel"] = str(label)
        set_ternary_label(self, "r", label, color=color, fontsize=fontsize)
        return self

    def _live_axes_inversion(self) -> tuple[bool, bool]:
        try:
            inv_x, inv_y = self._handle.axes_inversion(self._id)
            return (bool(inv_x), bool(inv_y))
        except Exception:
            return (bool(self._invert_x), bool(self._invert_y))

    def set_xlim(
        self,
        left: Any = None,
        right: Any = None,
        *,
        emit: bool = True,
        auto: bool | None = None,
        xmin: Any = None,
        xmax: Any = None,
    ) -> Axes:
        if left is None and xmin is not None:
            left = xmin
        if right is None and xmax is not None:
            right = xmax
        if left is None and right is None:
            return self
        if right is None and isinstance(left, (tuple, list, np.ndarray)):
            raw_lo, raw_hi = left[0], left[1]
        else:
            raw_lo, raw_hi = left, right
        if raw_lo is None and raw_hi is None:
            return self
        has_dt = _mp_data.is_datetime_scalar(raw_lo) or _mp_data.is_datetime_scalar(
            raw_hi
        )
        if raw_lo is None or raw_hi is None:
            cur_lo, cur_hi = self.get_xlim()
            lo = _mp_data.coerce_coord_scalar(raw_lo) if raw_lo is not None else cur_lo
            hi = _mp_data.coerce_coord_scalar(raw_hi) if raw_hi is not None else cur_hi
        else:
            lo = _mp_data.coerce_coord_scalar(raw_lo)
            hi = _mp_data.coerce_coord_scalar(raw_hi)
        fmt_kw: dict[str, Any] = {}
        if has_dt:
            self._is_datetime_x = True
            fmt_kw["xscale"] = "datetime"
        if math.isfinite(lo) and math.isfinite(hi) and lo > hi:
            ordered = (hi, lo)
            self._invert_x = True
            self._auto_inverted_x = True
            fmt_kw["xlim"] = ordered
            fmt_kw["invert_x"] = True
            self._format_meta["xlim"] = ordered
        else:
            ordered = (lo, hi)
            fmt_kw["xlim"] = ordered
            if math.isfinite(lo) and math.isfinite(hi) and lo < hi:
                self._invert_x = False
                self._auto_inverted_x = False
                self._user_invert_x = False
                fmt_kw["invert_x"] = False
            self._format_meta["xlim"] = ordered
        self._user_xlim = True
        self._handle.format_axes(self._id, **fmt_kw)
        if self._data_insets:
            self._update_data_insets()
        if self._datashade_layers:
            self._refresh_datashade_layers()
        return self

    def get_xlim(self) -> tuple[float, float]:
        inv_x, _ = self._live_axes_inversion()
        if "xlim" in self._format_meta:
            lo, hi = self._format_meta["xlim"]
            lo_f, hi_f = float(lo), float(hi)
            return (hi_f, lo_f) if (inv_x and lo_f < hi_f) else (lo_f, hi_f)
        try:
            layout = json.loads(self._handle.layout_json())
            ax_lay = _find_axes_layout_entry(layout, self._id)
            if ax_lay is not None and "x_bounds" in ax_lay:
                bx = ax_lay["x_bounds"]
                lo_f, hi_f = float(bx[0]), float(bx[1])
                return (hi_f, lo_f) if (inv_x and lo_f < hi_f) else (lo_f, hi_f)
        except Exception:
            pass
        return (1.0, 0.0) if inv_x else (0.0, 1.0)

    def set_ylim(
        self,
        bottom: Any = None,
        top: Any = None,
        *,
        emit: bool = True,
        auto: bool | None = None,
        ymin: Any = None,
        ymax: Any = None,
    ) -> Axes:
        if bottom is None and ymin is not None:
            bottom = ymin
        if top is None and ymax is not None:
            top = ymax
        if bottom is None and top is None:
            return self
        if top is None and isinstance(bottom, (tuple, list, np.ndarray)):
            raw_lo, raw_hi = bottom[0], bottom[1]
        else:
            raw_lo, raw_hi = bottom, top
        if raw_lo is None and raw_hi is None:
            return self
        has_dt = _mp_data.is_datetime_scalar(raw_lo) or _mp_data.is_datetime_scalar(
            raw_hi
        )
        if raw_lo is None or raw_hi is None:
            cur_lo, cur_hi = self.get_ylim()
            lo = _mp_data.coerce_coord_scalar(raw_lo) if raw_lo is not None else cur_lo
            hi = _mp_data.coerce_coord_scalar(raw_hi) if raw_hi is not None else cur_hi
        else:
            lo = _mp_data.coerce_coord_scalar(raw_lo)
            hi = _mp_data.coerce_coord_scalar(raw_hi)
        fmt_kw: dict[str, Any] = {}
        if has_dt:
            self._is_datetime_y = True
            fmt_kw["yscale"] = "datetime"
        if math.isfinite(lo) and math.isfinite(hi) and lo > hi:
            ordered = (hi, lo)
            self._invert_y = True
            self._auto_inverted_y = True
            fmt_kw["ylim"] = ordered
            fmt_kw["invert_y"] = True
            self._format_meta["ylim"] = ordered
        else:
            ordered = (lo, hi)
            fmt_kw["ylim"] = ordered
            if math.isfinite(lo) and math.isfinite(hi) and lo < hi:
                self._invert_y = False
                self._auto_inverted_y = False
                self._user_invert_y = False
                fmt_kw["invert_y"] = False
            self._format_meta["ylim"] = ordered
        self._user_ylim = True
        self._handle.format_axes(self._id, **fmt_kw)
        if self._data_insets:
            self._update_data_insets()
        if self._datashade_layers:
            self._refresh_datashade_layers()
        return self

    def get_ylim(self) -> tuple[float, float]:
        _, inv_y = self._live_axes_inversion()
        if "ylim" in self._format_meta:
            lo, hi = self._format_meta["ylim"]
            lo_f, hi_f = float(lo), float(hi)
            return (hi_f, lo_f) if (inv_y and lo_f < hi_f) else (lo_f, hi_f)
        try:
            layout = json.loads(self._handle.layout_json())
            ax_lay = _find_axes_layout_entry(layout, self._id)
            if ax_lay is not None and "y_bounds" in ax_lay:
                by = ax_lay["y_bounds"]
                lo_f, hi_f = float(by[0]), float(by[1])
                return (hi_f, lo_f) if (inv_y and lo_f < hi_f) else (lo_f, hi_f)
        except Exception:
            pass
        return (1.0, 0.0) if inv_y else (0.0, 1.0)

    def get_xticks(self, *, minor: bool = False) -> np.ndarray:
        if not minor and "xticks" in self._format_meta:
            return np.asarray(self._format_meta["xticks"], dtype=np.float64)
        try:
            layout = json.loads(self._handle.layout_json())
            ax_lay = _find_axes_layout_entry(layout, self._id)
            if ax_lay is not None:
                key = "minor" if minor else "major"
                ticks = ((ax_lay.get("x_ticks") or {}).get(key)) or []
                return np.asarray([float(t["value"]) for t in ticks], dtype=np.float64)
        except Exception:
            pass
        return np.asarray([], dtype=np.float64)

    def get_yticks(self, *, minor: bool = False) -> np.ndarray:
        if not minor and "yticks" in self._format_meta:
            return np.asarray(self._format_meta["yticks"], dtype=np.float64)
        try:
            layout = json.loads(self._handle.layout_json())
            ax_lay = _find_axes_layout_entry(layout, self._id)
            if ax_lay is not None:
                key = "minor" if minor else "major"
                ticks = ((ax_lay.get("y_ticks") or {}).get(key)) or []
                return np.asarray([float(t["value"]) for t in ticks], dtype=np.float64)
        except Exception:
            pass
        return np.asarray([], dtype=np.float64)

    def get_xticklabels(self, *, minor: bool = False) -> list[_TickLabelProxy]:
        vis = self._format_meta.get("xticklabelloc") not in (False, "none", "neither")
        if not minor and "xticklabels" in self._format_meta:
            return [
                _TickLabelProxy(str(s), visible=vis, ax=self, axis="x")
                for s in self._format_meta["xticklabels"]
            ]
        try:
            layout = json.loads(self._handle.layout_json())
            ax_lay = _find_axes_layout_entry(layout, self._id)
            if ax_lay is not None:
                key = "minor" if minor else "major"
                ticks = ((ax_lay.get("x_ticks") or {}).get(key)) or []
                return [
                    _TickLabelProxy(
                        str(t.get("label", "")), visible=vis, ax=self, axis="x"
                    )
                    for t in ticks
                ]
        except Exception:
            pass
        return []

    def get_yticklabels(self, *, minor: bool = False) -> list[_TickLabelProxy]:
        vis = self._format_meta.get("yticklabelloc") not in (False, "none", "neither")
        if not minor and "yticklabels" in self._format_meta:
            return [
                _TickLabelProxy(str(s), visible=vis, ax=self, axis="y")
                for s in self._format_meta["yticklabels"]
            ]
        try:
            layout = json.loads(self._handle.layout_json())
            ax_lay = _find_axes_layout_entry(layout, self._id)
            if ax_lay is not None:
                key = "minor" if minor else "major"
                ticks = ((ax_lay.get("y_ticks") or {}).get(key)) or []
                return [
                    _TickLabelProxy(
                        str(t.get("label", "")), visible=vis, ax=self, axis="y"
                    )
                    for t in ticks
                ]
        except Exception:
            pass
        return []

    def set_zlim(self, bottom: Any = None, top: float | None = None) -> Axes:
        if top is None and isinstance(bottom, (tuple, list, np.ndarray)):
            lo, hi = float(bottom[0]), float(bottom[1])
        else:
            lo, hi = float(bottom), float(top)  # type: ignore[arg-type]
        self._handle.format_axes(self._id, zlim=(lo, hi))
        return self

    def set_xscale(self, value: Any, **kwargs: Any) -> Axes:
        unwrapped = _unwrap_plotato_spec(value)
        spec: Any = (
            {"kind": unwrapped, **kwargs}
            if (kwargs and isinstance(unwrapped, str))
            else unwrapped
        )
        self._handle.format_axes(self._id, xscale=spec)
        if self._datashade_layers:
            self._refresh_datashade_layers()
        return self

    def set_yscale(self, value: Any, **kwargs: Any) -> Axes:
        unwrapped = _unwrap_plotato_spec(value)
        spec: Any = (
            {"kind": unwrapped, **kwargs}
            if (kwargs and isinstance(unwrapped, str))
            else unwrapped
        )
        self._handle.format_axes(self._id, yscale=spec)
        if self._datashade_layers:
            self._refresh_datashade_layers()
        return self

    def set_zscale(self, value: Any, **kwargs: Any) -> Axes:
        unwrapped = _unwrap_plotato_spec(value)
        spec: Any = (
            {"kind": unwrapped, **kwargs}
            if (kwargs and isinstance(unwrapped, str))
            else unwrapped
        )
        self._handle.format_axes(self._id, zscale=spec)
        return self

    def grid(
        self,
        visible: bool | None = None,
        which: str = "major",
        axis: str = "both",
        **kwargs: Any,
    ) -> Axes:
        flag = True if visible is None else bool(visible)
        ax_norm = str(axis).strip().lower()
        which_norm = str(which).strip().lower()
        gx: bool | None = None
        gy: bool | None = None
        gmx: bool | None = None
        gmy: bool | None = None
        if which_norm in ("major", "both"):
            gx = flag if ax_norm in ("both", "x") else None
            gy = flag if ax_norm in ("both", "y") else None
        if which_norm in ("minor", "both"):
            gmx = flag if ax_norm in ("both", "x") else None
            gmy = flag if ax_norm in ("both", "y") else None

        raw_ls = kwargs.get("linestyle", kwargs.get("ls"))
        raw_lw = kwargs.get("linewidth", kwargs.get("lw"))
        raw_alpha = kwargs.get("alpha")
        raw_color = kwargs.get("color", kwargs.get("c"))
        ls_str = str(raw_ls) if raw_ls is not None else None
        lw_val = float(raw_lw) if raw_lw is not None else None
        alpha_val = float(raw_alpha) if raw_alpha is not None else None
        col_str = (
            (_coerce_single_color(raw_color) or str(raw_color))
            if raw_color is not None
            else None
        )

        fmt_kw: dict[str, Any] = {
            "grid_x": gx,
            "grid_y": gy,
            "grid_minor_x": gmx,
            "grid_minor_y": gmy,
        }
        if ax_norm in ("both", "x"):
            if ls_str is not None:
                fmt_kw["grid_linestyle_x"] = ls_str
            if lw_val is not None:
                fmt_kw["grid_linewidth_x"] = lw_val
            if alpha_val is not None:
                fmt_kw["grid_alpha_x"] = alpha_val
            if col_str is not None:
                fmt_kw["grid_color_x"] = col_str
        if ax_norm in ("both", "y"):
            if ls_str is not None:
                fmt_kw["grid_linestyle_y"] = ls_str
            if lw_val is not None:
                fmt_kw["grid_linewidth_y"] = lw_val
            if alpha_val is not None:
                fmt_kw["grid_alpha_y"] = alpha_val
            if col_str is not None:
                fmt_kw["grid_color_y"] = col_str

        self._handle.format_axes(self._id, **fmt_kw)
        return self

    def invert_xaxis(self) -> Axes:
        cur_x, _ = self._live_axes_inversion()
        self._invert_x = not cur_x
        self._user_invert_x = True
        self._auto_inverted_x = False
        self._handle.format_axes(self._id, invert_x=self._invert_x)
        return self

    def invert_yaxis(self) -> Axes:
        _, cur_y = self._live_axes_inversion()
        self._invert_y = not cur_y
        self._user_invert_y = True
        self._auto_inverted_y = False
        self._handle.format_axes(self._id, invert_y=self._invert_y)
        return self

    def xaxis_inverted(self) -> bool:
        return self._live_axes_inversion()[0]

    def yaxis_inverted(self) -> bool:
        return self._live_axes_inversion()[1]

    def set_aspect(
        self,
        aspect: Any,
        adjustable: str | None = None,
        anchor: str | None = None,
        share: bool = False,
    ) -> Axes:
        if anchor is not None:
            self.set_anchor(anchor, share=share)
        self._handle.format_axes(self._id, aspect=aspect)
        return self

    def set_box_aspect(self, aspect: float | None = None) -> Axes:
        """Set the physical box aspect ratio (height / width) of the axes."""
        self._box_aspect = None if aspect is None else float(aspect)
        self._handle.format_axes(
            self._id,
            aspect="auto" if aspect is None else float(aspect),
        )
        return self

    def set_anchor(
        self, anchor: str | tuple[float, float], share: bool = False
    ) -> Axes:
        """Set the Matplotlib-compatible anchor position for an axes box."""
        self._anchor = anchor
        return self

    def get_anchor(self) -> str | tuple[float, float]:
        """Return the configured anchor position (defaults to ``'C'``)."""
        return getattr(self, "_anchor", "C")

    def set_axisbelow(self, b: bool | str) -> Axes:
        """Set whether axis ticks and gridlines are drawn below artists.

        Parameters
        ----------
        b : bool or {"line"}
            ``True`` draws gridlines below patches and lines (default);
            ``"line"`` draws gridlines above patches and below lines/series;
            ``False`` draws gridlines above both patches and lines/series.

        Returns
        -------
        Axes
            This axes for method chaining.

        Example
        -------
        >>> fig, ax = plt.subplots()
        >>> ax.set_axisbelow(True)
        >>> ax.get_axisbelow()
        True
        """
        if isinstance(b, bool):
            val: bool | str = b
            mode = "below" if b else "above"
        elif isinstance(b, str) and b.strip().lower() == "line":
            val = "line"
            mode = "line"
        else:
            raise ValueError(f"axisbelow must be True, False, or 'line', got {b!r}")
        self._axisbelow = val
        self._format_meta["axisbelow"] = val
        self._handle.set_axes_axisbelow(self._id, mode)
        return self

    def get_axisbelow(self) -> bool | str:
        """Return whether axis ticks and gridlines are drawn below artists."""
        return getattr(self, "_axisbelow", rc["axes.axisbelow"])

    def _snapshot_spines_from_spec(self) -> list[str] | str | None:
        """Read currently enabled spine sides from Rust spec without mutating overrides."""
        try:
            spec = json.loads(self._handle.spec_meta_json())
            from .patches import _find_axes_spec_and_host

            ax_entry, _, _ = _find_axes_spec_and_host(spec, int(self._id))
            if ax_entry is not None:
                sp = (ax_entry.get("config") or {}).get("spines")
                if isinstance(sp, dict):
                    sides = [s for s in ("top", "right", "bottom", "left") if sp.get(s)]
                    return sides if sides else "none"
        except Exception:
            pass
        return None

    def set_frame_on(self, b: bool) -> Axes:
        """Set whether the axes frame (spines and background patch) is drawn."""
        flag = bool(b)
        self._frame_on = flag
        self._handle.set_axes_visibility(self._id, frame_on=flag)
        return self

    def get_frame_on(self) -> bool:
        """Return whether the axes frame (spines and background patch) is visible."""
        return bool(getattr(self, "_frame_on", True))

    def set_axis_off(self) -> Axes:
        """Turn off axis spines, ticks, tick labels, gridlines, axis labels, and axes background frame."""
        self._axis_on = False
        self._handle.set_axes_visibility(self._id, axis_on=False)
        return self

    def set_axis_on(self) -> Axes:
        """Turn axis spines, ticks, tick labels, gridlines, axis labels, and axes background frame back on."""
        self._axis_on = True
        self._handle.set_axes_visibility(self._id, axis_on=True)
        return self

    def axis(self, arg: Any = None, **kwargs: Any) -> Any:
        """Matplotlib-compatible ``ax.axis('off'|'on'|'equal'|'scaled'|'auto'|[xmin, xmax, ymin, ymax])``."""
        if isinstance(arg, str):
            low = arg.strip().lower()
            if low == "off":
                self.set_axis_off()
                return self.get_xlim() + self.get_ylim()
            if low == "on":
                self.set_axis_on()
                return self.get_xlim() + self.get_ylim()
            if low in ("equal", "scaled"):
                self.set_aspect("equal")
                return self.get_xlim() + self.get_ylim()
            if low in ("auto", "normal"):
                self.set_aspect("auto")
                return self.get_xlim() + self.get_ylim()
            if low == "tight":
                self.margins(0.0)
                return self.get_xlim() + self.get_ylim()
        elif isinstance(arg, (list, tuple)) and len(arg) == 4:
            self.set_xlim(float(arg[0]), float(arg[1]))
            self.set_ylim(float(arg[2]), float(arg[3]))
        return self.get_xlim() + self.get_ylim()

    def set_xticks(self, ticks: Any, labels: Sequence[str] | None = None) -> Axes:
        tick_list = [float(t) for t in ticks] if ticks is not None else None
        lbl_list = [str(s) for s in labels] if labels is not None else None
        if tick_list is not None:
            self._format_meta["xticks"] = tick_list
        if lbl_list is not None:
            self._format_meta["xticklabels"] = lbl_list
        self._handle.format_axes(
            self._id,
            xticks=ticks,
            xticklabels=lbl_list,
        )
        return self

    def set_yticks(self, ticks: Any, labels: Sequence[str] | None = None) -> Axes:
        tick_list = [float(t) for t in ticks] if ticks is not None else None
        lbl_list = [str(s) for s in labels] if labels is not None else None
        if tick_list is not None:
            self._format_meta["yticks"] = tick_list
        if lbl_list is not None:
            self._format_meta["yticklabels"] = lbl_list
        self._handle.format_axes(
            self._id,
            yticks=ticks,
            yticklabels=lbl_list,
        )
        return self

    def set_xticklabels(
        self, labels: Sequence[Any], *, rotation: Any = None, **kwargs: Any
    ) -> list[_TextProxy]:
        str_labels = [str(s) for s in labels]
        self._format_meta["xticklabels"] = str_labels
        rot_val = (
            (
                90.0
                if str(rotation).lower() == "vertical"
                else (0.0 if str(rotation).lower() == "horizontal" else float(rotation))
            )
            if rotation is not None
            else None
        )
        fs_raw = kwargs.get("fontsize", kwargs.get("size"))
        fs_pt = _coerce_fontsize_pt(fs_raw) if fs_raw is not None else None
        col = kwargs.get("color")
        fw = kwargs.get("fontweight", kwargs.get("weight"))
        fmt_kw: dict[str, Any] = {
            "xticklabels": str_labels,
            "tick_rotation_x": rot_val,
        }
        if fw is not None:
            self._format_meta["xticklabelweight"] = str(fw)
            fmt_kw["tick_label_weight_x"] = str(fw)
        if fs_pt is not None:
            fmt_kw["tick_label_size_x"] = fs_pt
            self._format_meta["xticklabelsize"] = fs_pt
        if col is not None:
            col_str = _coerce_single_color(col) or str(col)
            fmt_kw["tick_label_color_x"] = col_str
            self._format_meta["xticklabelcolor"] = col_str
        self._handle.format_axes(self._id, **fmt_kw)
        proxies = [_TextProxy(s) for s in str_labels]
        for p in proxies:
            if rot_val is not None:
                p.set_rotation(rot_val)
            if fs_pt is not None:
                p.set_fontsize(fs_pt)
            if col is not None:
                p.set_color(col)
            if fw is not None:
                p.set_fontweight(fw)
        return proxies

    def set_yticklabels(
        self, labels: Sequence[Any], *, rotation: Any = None, **kwargs: Any
    ) -> list[_TextProxy]:
        str_labels = [str(s) for s in labels]
        self._format_meta["yticklabels"] = str_labels
        rot_val = (
            (
                90.0
                if str(rotation).lower() == "vertical"
                else (0.0 if str(rotation).lower() == "horizontal" else float(rotation))
            )
            if rotation is not None
            else None
        )
        fs_raw = kwargs.get("fontsize", kwargs.get("size"))
        fs_pt = _coerce_fontsize_pt(fs_raw) if fs_raw is not None else None
        col = kwargs.get("color")
        fw = kwargs.get("fontweight", kwargs.get("weight"))
        fmt_kw: dict[str, Any] = {
            "yticklabels": str_labels,
            "tick_rotation_y": rot_val,
        }
        if fw is not None:
            self._format_meta["yticklabelweight"] = str(fw)
            fmt_kw["tick_label_weight_y"] = str(fw)
        if fs_pt is not None:
            fmt_kw["tick_label_size_y"] = fs_pt
            self._format_meta["yticklabelsize"] = fs_pt
        if col is not None:
            col_str = _coerce_single_color(col) or str(col)
            fmt_kw["tick_label_color_y"] = col_str
            self._format_meta["yticklabelcolor"] = col_str
        self._handle.format_axes(self._id, **fmt_kw)
        proxies = [_TextProxy(s) for s in str_labels]
        for p in proxies:
            if rot_val is not None:
                p.set_rotation(rot_val)
            if fs_pt is not None:
                p.set_fontsize(fs_pt)
            if col is not None:
                p.set_color(col)
            if fw is not None:
                p.set_fontweight(fw)
        return proxies

    def set_facecolor(self, color: str) -> Axes:
        self._facecolor = None if color is None else str(color)
        self._handle.format_axes(self._id, facecolor=color)
        return self

    def margins(
        self,
        *margins: float,
        x: float | None = None,
        y: float | None = None,
        tight: bool | None = True,
    ) -> Axes | tuple[float, float]:
        if not margins and x is None and y is None:
            return (
                float(self._format_meta.get("xmargin", 0.05)),
                float(self._format_meta.get("ymargin", 0.05)),
            )
        if len(margins) == 1:
            x = y = float(margins[0])
        elif len(margins) >= 2:
            x, y = float(margins[0]), float(margins[1])
        if x is not None:
            self._format_meta["xmargin"] = float(x)
        if y is not None:
            self._format_meta["ymargin"] = float(y)
        self._handle.format_axes(
            self._id,
            margin_x=float(x) if x is not None else None,
            margin_y=float(y) if y is not None else None,
        )
        return self

    def tick_params(
        self,
        axis: str = "both",
        which: str = "major",
        **kwargs: Any,
    ) -> Axes:
        """Configure ticks and tick labels (Matplotlib `tick_params` translated to `self.format(...)`)."""
        ax_norm = str(axis).strip().lower()
        if ax_norm not in ("both", "x", "y"):
            raise ValueError(
                f"tick_params axis must be 'both', 'x', or 'y', got {axis!r}"
            )
        which_norm = str(which).strip().lower()
        if which_norm not in ("major", "minor", "both"):
            raise ValueError(
                f"tick_params which must be 'major', 'minor', or 'both', got {which!r}"
            )

        self._tick_params_meta[(ax_norm, which_norm)] = dict(kwargs)
        fmt_kw: dict[str, Any] = {}

        tlen = kwargs.get("length")
        tlen_f = float(tlen) if tlen is not None else None

        if which_norm == "minor":
            if tlen_f is not None and tlen_f == 0.0:
                if ax_norm in ("both", "x"):
                    fmt_kw["xtickminor"] = False
                    fmt_kw["xtickminorlen"] = 0.0
                if ax_norm in ("both", "y"):
                    fmt_kw["ytickminor"] = False
                    fmt_kw["ytickminorlen"] = 0.0
            else:
                if ax_norm in ("both", "x"):
                    fmt_kw["xtickminor"] = True
                    if tlen_f is not None:
                        fmt_kw["xtickminorlen"] = tlen_f
                if ax_norm in ("both", "y"):
                    fmt_kw["ytickminor"] = True
                    if tlen_f is not None:
                        fmt_kw["ytickminorlen"] = tlen_f
        elif which_norm == "major":
            if tlen_f is not None:
                if ax_norm == "both":
                    fmt_kw["ticklen"] = tlen_f
                elif ax_norm == "x":
                    fmt_kw["xticklen"] = tlen_f
                else:
                    fmt_kw["yticklen"] = tlen_f
        else:  # which_norm == "both"
            enable_minor = tlen_f is None or tlen_f > 0.0
            if ax_norm in ("both", "x"):
                fmt_kw["xtickminor"] = enable_minor
                if tlen_f is not None:
                    fmt_kw["xticklen"] = tlen_f
                    fmt_kw["xtickminorlen"] = tlen_f
            if ax_norm in ("both", "y"):
                fmt_kw["ytickminor"] = enable_minor
                if tlen_f is not None:
                    fmt_kw["yticklen"] = tlen_f
                    fmt_kw["ytickminorlen"] = tlen_f

        direction = kwargs.get("direction")
        if direction is not None:
            if ax_norm == "both":
                fmt_kw["tickdir"] = str(direction)
            elif ax_norm == "x":
                fmt_kw["xtickdir"] = str(direction)
            else:
                fmt_kw["ytickdir"] = str(direction)

        rust_color_kw: dict[str, Any] = {}
        color = kwargs.get("color", kwargs.get("colors"))
        if color is not None:
            c_str = _coerce_single_color(color) or str(color)
            if which_norm in ("major", "both"):
                if ax_norm in ("both", "x"):
                    rust_color_kw["tick_color_x"] = c_str
                    self._format_meta["xtickcolor"] = c_str
                if ax_norm in ("both", "y"):
                    rust_color_kw["tick_color_y"] = c_str
                    self._format_meta["ytickcolor"] = c_str
            if which_norm in ("minor", "both"):
                if ax_norm in ("both", "x"):
                    rust_color_kw["tick_minor_color_x"] = c_str
                    self._format_meta["xtickminorcolor"] = c_str
                if ax_norm in ("both", "y"):
                    rust_color_kw["tick_minor_color_y"] = c_str
                    self._format_meta["ytickminorcolor"] = c_str

        labelsize = kwargs.get("labelsize")
        if labelsize is not None and which_norm in ("major", "both"):
            if ax_norm == "both":
                fmt_kw["ticklabelsize"] = labelsize
            elif ax_norm == "x":
                fmt_kw["xticklabelsize"] = labelsize
            else:
                fmt_kw["yticklabelsize"] = labelsize

        labelcolor = kwargs.get("labelcolor", kwargs.get("colors"))
        if labelcolor is not None and which_norm in ("major", "both"):
            lc_str = _coerce_single_color(labelcolor) or str(labelcolor)
            if ax_norm in ("both", "x"):
                rust_color_kw["tick_label_color_x"] = lc_str
                self._format_meta["xticklabelcolor"] = lc_str
            if ax_norm in ("both", "y"):
                rust_color_kw["tick_label_color_y"] = lc_str
                self._format_meta["yticklabelcolor"] = lc_str

        rot = kwargs.get("labelrotation", kwargs.get("rotation"))
        if rot is not None:
            if ax_norm in ("both", "x"):
                fmt_kw["xrotation"] = float(rot)
            if ax_norm in ("both", "y"):
                fmt_kw["yrotation"] = float(rot)

        twidth = kwargs.get("width")
        if twidth is not None:
            if ax_norm == "both":
                fmt_kw["tickwidth"] = float(twidth)
            elif ax_norm == "x":
                fmt_kw["xtickwidth"] = float(twidth)
            else:
                fmt_kw["ytickwidth"] = float(twidth)

        def _sides_from_loc(raw: Any, default_side: str) -> set[str]:
            if raw is None:
                return {default_side}
            if raw is False:
                return set()
            if raw is True:
                return {default_side}
            s = str(raw).strip().lower()
            if s in ("neither", "none", "off", "false", ""):
                return set()
            if s in ("both", "all"):
                return (
                    {"top", "bottom"}
                    if default_side in ("top", "bottom")
                    else {"left", "right"}
                )
            if s in ("t", "top"):
                return {"top"}
            if s in ("b", "bottom"):
                return {"bottom"}
            if s in ("l", "left"):
                return {"left"}
            if s in ("r", "right"):
                return {"right"}
            return {default_side}

        def _loc_from_sides(sides: set[str], primary: str, secondary: str) -> str:
            if primary in sides and secondary in sides:
                return "both"
            if primary in sides:
                return primary
            if secondary in sides:
                return secondary
            return "neither"

        if ax_norm in ("both", "x"):
            top_v = kwargs.get("top")
            bot_v = kwargs.get("bottom")
            ltop_v = kwargs.get("labeltop")
            lbot_v = kwargs.get("labelbottom")
            if which_norm == "minor":
                if (bot_v is False and top_v is not True) or (
                    top_v is False and bot_v is False
                ):
                    fmt_kw["xtickminor"] = False
            else:
                if top_v is not None or bot_v is not None:
                    x_sides = _sides_from_loc(
                        self._format_meta.get("xtickloc"), "bottom"
                    )
                    if top_v is True:
                        x_sides.add("top")
                    elif top_v is False:
                        x_sides.discard("top")
                    if bot_v is True:
                        x_sides.add("bottom")
                    elif bot_v is False:
                        x_sides.discard("bottom")
                    fmt_kw["xtickloc"] = _loc_from_sides(x_sides, "bottom", "top")

                if ltop_v is not None or lbot_v is not None:
                    xl_sides = _sides_from_loc(
                        self._format_meta.get("xticklabelloc"), "bottom"
                    )
                    if ltop_v is True:
                        xl_sides.add("top")
                    elif ltop_v is False:
                        xl_sides.discard("top")
                    if lbot_v is True:
                        xl_sides.add("bottom")
                    elif lbot_v is False:
                        xl_sides.discard("bottom")
                    fmt_kw["xticklabelloc"] = _loc_from_sides(xl_sides, "bottom", "top")

        if ax_norm in ("both", "y"):
            left_v = kwargs.get("left")
            right_v = kwargs.get("right")
            lleft_v = kwargs.get("labelleft")
            lright_v = kwargs.get("labelright")
            if which_norm == "minor":
                if (left_v is False and right_v is not True) or (
                    left_v is False and right_v is False
                ):
                    fmt_kw["ytickminor"] = False
            else:
                if left_v is not None or right_v is not None:
                    y_sides = _sides_from_loc(self._format_meta.get("ytickloc"), "left")
                    if left_v is True:
                        y_sides.add("left")
                    elif left_v is False:
                        y_sides.discard("left")
                    if right_v is True:
                        y_sides.add("right")
                    elif right_v is False:
                        y_sides.discard("right")
                    fmt_kw["ytickloc"] = _loc_from_sides(y_sides, "left", "right")

                if lleft_v is not None or lright_v is not None:
                    yl_sides = _sides_from_loc(
                        self._format_meta.get("yticklabelloc"), "left"
                    )
                    if lleft_v is True:
                        yl_sides.add("left")
                    elif lleft_v is False:
                        yl_sides.discard("left")
                    if lright_v is True:
                        yl_sides.add("right")
                    elif lright_v is False:
                        yl_sides.discard("right")
                    fmt_kw["yticklabelloc"] = _loc_from_sides(yl_sides, "left", "right")

        if fmt_kw:
            self.format(**fmt_kw)
        if rust_color_kw:
            self._handle.format_axes(self._id, **rust_color_kw)
        return self
