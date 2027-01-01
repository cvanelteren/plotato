"""Axes clearing, prop cycle, extra metadata, and title/abc resolution helpers."""

from __future__ import annotations

import logging
from typing import Any, TYPE_CHECKING, cast

from ._typing import CycleLike, FormatterLike, LocatorLike
from ._axes_helpers import (
    _coerce_unit_pt,
    _unwrap_plotato_spec,
)
from .colors import resolve_cycle_spec
from .rc import rc
from .units import units as _units

if TYPE_CHECKING:
    from .axes import Axes


if TYPE_CHECKING:
    from ._typing_protocols import _AxesMixinHost as _MixinBase
else:
    _MixinBase = object

_LOGGER = logging.getLogger("plotato")


class _AxesFormatTitlesMixin(_MixinBase):
    """Axes clearing, prop cycle, extra metadata, and title/abc resolution helpers."""

    def set_prop_cycle(self, cycle: CycleLike, **kwargs: object) -> Axes:
        """Set the axes property/color cycle from a cycle name, :class:`Cycle`, or color sequence.

        Parameters
        ----------
        cycle : str, Cycle, sequence of color, or None
            Palette/cycle name (e.g. ``"colorblind"``, ``"okabe_ito"``), :class:`Cycle`
            instance, sequence of CSS/hex colors, or ``None`` when supplying ``color=`` via kwargs.
        **kwargs : Any
            Matplotlib-compatible keyword shorthand such as ``color=[...]``.

        Returns
        -------
        Axes
            ``self`` for method chaining.
        """
        if cycle is None and "color" in kwargs:
            cycle = kwargs["color"]
        if cycle is None:
            return cast("Axes", self)
        return self.format(cycle=resolve_cycle_spec(cycle))

    def get_center_of_axes(self) -> tuple[float, float]:
        """Return the normalized center ``(0.5, 0.5)`` of the axes.

        Returns
        -------
        tuple of (float, float)
            Axes-fraction center point ``(0.5, 0.5)``.
        """
        return (0.5, 0.5)

    def cla(self, *, _clear_figure_insets: bool = False) -> Axes:
        """Clear all series, patches, annotations, insets, panels, twins, and axes-level guides.

        Parameters
        ----------
        _clear_figure_insets : bool, default False
            Internal flag controlling whether independent figure-relative overlays hosted
            on this axes are also removed (used by :meth:`Figure.clear`).

        Returns
        -------
        Axes
            ``self`` for method chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> x = np.linspace(0.0, 2.0 * np.pi, 100)
        >>> fig, ax = plt.subplots()
        >>> ax.plot(x, np.sin(x), color="#2563eb")
        >>> ax.cla()
        >>> ax.plot(x, np.cos(x), color="#dc2626")
        >>> assert len(fig.to_svg()) > 0
        """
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
                    kept: list[object] = []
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
        for rec in self._fancy_arrows:
            if isinstance(rec, dict):
                rec["detached"] = True
        self._fancy_arrows.clear()
        self._blended_annotations.clear()
        self._transformed_patches.clear()
        live_lcs = getattr(self, "_live_line_collections", None)
        if isinstance(live_lcs, list):
            for rec in live_lcs:
                if isinstance(rec, dict):
                    rec["detached"] = True
            live_lcs.clear()
        self._scatter_pinned_xlim = None
        self._scatter_pinned_ylim = None
        self.lines.clear()
        self.collections.clear()
        self.patches.clear()
        for txt_proxy in self.texts:
            detach_fn = getattr(txt_proxy, "_detach", None)
            if callable(detach_fn):
                detach_fn()
        self.texts.clear()
        self._ann_count_next = 0
        self._editor_arrow_seq_next = 0
        self._clear_generation = int(getattr(self, "_clear_generation", 0)) + 1
        fig_meta_ref = getattr(self, "_figure", None)
        if fig_meta_ref is not None:
            for meta_attr in ("_editor_ann_meta", "_editor_arrow_meta"):
                m_dict = getattr(fig_meta_ref, meta_attr, None)
                if isinstance(m_dict, dict):
                    m_dict.pop(int(self._id), None)
        self.containers.clear()
        self._labeled_handles.clear()
        self._last_legend_entries = None
        self._last_legend_ref = None
        fig_ref = getattr(self, "_figure", None)
        if fig_ref is not None:
            for fig_attr in (
                "_custom_arrow_axes",
                "_fancy_arrow_axes",
                "_transformed_patch_axes",
                "_blended_annotation_axes",
                "_live_collection_axes",
            ):
                tracked = getattr(fig_ref, fig_attr, None)
                if isinstance(tracked, list):
                    setattr(
                        fig_ref,
                        fig_attr,
                        [a for a in tracked if a is not self],
                    )
            dirty_texts = getattr(fig_ref, "_dirty_text_proxies", None)
            if isinstance(dirty_texts, list):
                kept_dirty = []
                for p in dirty_texts:
                    if getattr(p, "_bind_kind", None) == "axes" and getattr(
                        p, "_bind_axes_id", None
                    ) == int(self._id):
                        detach_fn = getattr(p, "_detach", None)
                        if callable(detach_fn):
                            detach_fn()
                    else:
                        kept_dirty.append(p)
                fig_ref._dirty_text_proxies = kept_dirty
        fig_q = getattr(fig_ref, "_guide_queue", None)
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
        if ab_mode != "below" and hasattr(self._handle, "set_axes_axisbelow"):
            try:
                self._handle.set_axes_axisbelow(self._id, ab_mode)
            except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
                _LOGGER.debug("Failed to restore axisbelow on axes clear: %s", exc)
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
        return cast("Axes", self)

    clear = cla

    @staticmethod
    def _coerce_tickwidth_pt(val: object) -> float | None:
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
    def _resolve_scale_arg(sc: object) -> object:
        if sc is None:
            return None
        if isinstance(sc, tuple) and len(sc) >= 1 and isinstance(sc[0], str):
            try:
                from .scales import Scale as _resolve_scale

                return _unwrap_plotato_spec(_resolve_scale(*sc))
            except (ImportError, KeyError, TypeError, ValueError):
                return str(sc[0])
        return _unwrap_plotato_spec(sc)

    @staticmethod
    def _is_datetime_scale_spec(sc: object) -> bool:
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
        lonminorlocator: LocatorLike,
        latminorlocator: LocatorLike,
        lonformatter: FormatterLike,
        latformatter: FormatterLike,
        xminorlocator: LocatorLike,
        yminorlocator: LocatorLike,
        extra_format_kwargs: dict[str, object],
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
            import inspect

            from ._typing import AxesExtraFormatKwargs as _AxesExtraFormatKwargs
            from .rosti import rosti_error as _rosti_error

            known_extra = _AxesExtraFormatKwargs.__annotations__
            for ek, ev in extra_format_kwargs.items():
                if ek not in known_extra:
                    valid_kwargs = set(known_extra) | {
                        name
                        for name, param in inspect.signature(
                            self.format
                        ).parameters.items()
                        if name != "self"
                        and param.kind is inspect.Parameter.KEYWORD_ONLY
                    }
                    raise TypeError(
                        _rosti_error(
                            "format",
                            f"Axes.format() got an unexpected keyword argument {ek!r}",
                            value=ek,
                            candidates=sorted(valid_kwargs),
                        )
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
        eff_title = (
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
