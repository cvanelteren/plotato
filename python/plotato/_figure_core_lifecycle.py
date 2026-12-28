"""Live viewer sync, handle rebinding, `delaxes`, `subplot`, and `subplots` methods."""

from __future__ import annotations

import json
import logging
import weakref
from typing import Any, TYPE_CHECKING, cast


from ._figure_grid import AxesGrid


from ._figure_grid import subplots


from ._plotato import FigureHandle
from .axes import (
    Axes,
)

if TYPE_CHECKING:
    pass
from ._figure_core_proxies import _LiveSyncHandle

if TYPE_CHECKING:
    from .figure import Figure


if TYPE_CHECKING:
    from ._typing_protocols import _FigureMixinHost as _MixinBase
else:
    _MixinBase = object

_LOGGER = logging.getLogger("plotato")


class _FigureCoreLifecycleMixin(_MixinBase):
    """Live viewer sync, handle rebinding, `delaxes`, `subplot`, and `subplots` methods."""

    def _bind_handle_all_axes(self, target_handle: Any) -> None:
        self._handle = target_handle
        seen: set[int] = set()

        def _rebind_ax(ax_obj: Any) -> None:
            if ax_obj is None or id(ax_obj) in seen:
                return
            seen.add(id(ax_obj))
            if hasattr(ax_obj, "_handle"):
                ax_obj._handle = target_handle
            pdict = getattr(ax_obj, "_panel_dict", None)
            if isinstance(pdict, dict):
                for plist in pdict.values():
                    for pax in plist:
                        _rebind_ax(pax)
            insets = getattr(ax_obj, "_insets", None)
            if isinstance(insets, list):
                for iax in insets:
                    _rebind_ax(iax)

        for a in self._axes:
            _rebind_ax(a)
        if self._grid is not None:
            for a in self._grid._axes:
                _rebind_ax(a)

    def _rebind_handle(self, new_handle: FigureHandle) -> None:
        if hasattr(self._handle, "next_colorbar_id") and hasattr(
            new_handle, "set_next_colorbar_id"
        ):
            try:
                new_handle.set_next_colorbar_id(int(self._handle.next_colorbar_id()))
            except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
                _LOGGER.debug(
                    "Failed to copy next_colorbar_id during handle rebind: %s", exc
                )
        target: object = new_handle
        if (
            self._live_viewer is not None
            and self._live_viewer.is_alive()
            and not isinstance(new_handle, _LiveSyncHandle)
        ):
            target = _LiveSyncHandle(new_handle, cast("Figure", self))
        self._bind_handle_all_axes(target)

    def _attach_live_sync(self) -> None:
        """Wrap the underlying `FigureHandle` with `_LiveSyncHandle` across this figure and all axes."""
        raw = self._handle
        proxy: object = (
            raw
            if isinstance(raw, _LiveSyncHandle)
            else _LiveSyncHandle(raw, cast("Figure", self))
        )
        self._bind_handle_all_axes(proxy)

    def _detach_live_sync(self) -> None:
        """Unwrap `_LiveSyncHandle` back to the raw `FigureHandle` once the live viewer closes."""
        self._live_viewer = None
        if isinstance(self._handle, _LiveSyncHandle):
            self._bind_handle_all_axes(self._handle._raw)

    def _serialize_live_spec(self) -> str:
        self._flush_guide_queue()
        spec_json = self._handle.to_json()
        if self._external_slots:
            from .external import inject_external_overlays_into_json

            spec_json = inject_external_overlays_into_json(
                spec_json, self._external_slots
            )
        return spec_json

    def _notify_live_viewer(self) -> None:
        """Push the current figure spec to the open live viewer window (no-op if none)."""
        if self._syncing_live_viewer:
            return
        viewer = self._live_viewer
        if viewer is None:
            return
        if not viewer.is_alive():
            self._detach_live_sync()
            return
        self._syncing_live_viewer = True
        try:
            spec_json = self._serialize_live_spec()
            if not viewer.update(spec_json):
                self._detach_live_sync()
        finally:
            self._syncing_live_viewer = False

    def refresh(self) -> Figure:
        """Explicitly push the latest figure specification to an open live viewer window.

        Returns
        -------
        Figure
            This figure for chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> t = np.linspace(0.0, 5.0, 100)
        >>> fig, ax = plt.subplots()
        >>> ax.plot(t, np.exp(-0.4 * t), color="#2563eb")
        >>> fig.refresh()
        >>> assert len(fig.axes) == 1
        """
        self._notify_live_viewer()
        return cast("Figure", self)

    def _axes_id_exists(self, aid: int) -> bool:
        try:
            self._handle.inset_descendant_ids(aid)
            return True
        except ValueError:
            return False

    def delaxes(self, ax: Axes) -> None:
        """Remove ``ax`` cleanly from the figure, its grid, and the underlying Rust ``FigureSpec``.

        Parameters
        ----------
        ax : Axes
            Subplot or positioned axes instance belonging to this figure.
        """
        if isinstance(ax, Axes) and getattr(ax, "_figure", None) is not self:
            raise ValueError(
                "Cannot remove an Axes that does not belong to this Figure"
            )
        ax_id = ax._id if isinstance(ax, Axes) else int(ax)

        # Preserve independent figure-relative overlays (`add_axes(..., transform="figure")`
        # and the figure-level artist overlay) when a grid subplot is deleted — including
        # when deleting the sole/last real subplot (by retaining a fresh hidden backing host).
        surviving_hosts = [a for a in self._axes if a._id != ax_id]
        deleting_host = any(a._id == ax_id for a in self._axes)
        if deleting_host:
            new_host: Axes | None = None
            if surviving_hosts:
                new_host = surviving_hosts[-1]
            elif self._added_axes or self._figure_patch_axes is not None:
                hidden_id = int(self._handle.create_hidden_backing_host())
                hidden_ax = Axes(
                    cast("Figure", self),
                    self._handle,
                    hidden_id,
                    is_3d=False,
                    _sync_rc=False,
                )
                hidden_ax._axis_on = False
                hidden_ax._frame_on = False
                hidden_ax._is_internal_backing_canvas = True
                self._axes.append(hidden_ax)
                self._implicit_canvas_ax = hidden_ax
                self._implicit_canvas_hidden = True
                new_host = hidden_ax
            if new_host is not None:
                try:
                    moved_ids = set(
                        self._handle.reparent_figure_insets(ax_id, new_host._id)
                    )
                except ValueError:
                    moved_ids = set()
                if moved_ids and isinstance(ax, Axes):
                    moved_wrappers = [
                        ins for ins in ax._insets if int(ins._id) in moved_ids
                    ]
                    ax._insets = [
                        ins for ins in ax._insets if int(ins._id) not in moved_ids
                    ]
                    for mw in moved_wrappers:
                        if not any(existing is mw for existing in new_host._insets):
                            new_host._insets.append(mw)

        self._axes = [a for a in self._axes if a._id != ax_id]
        self._handle.remove_axes(ax_id)

        valid_ids = {int(i) for i in self._handle.all_axes_ids()}
        self._added_axes = [a for a in self._added_axes if int(a._id) in valid_ids]
        self._figure_axes_rects = [
            entry
            for entry in self._figure_axes_rects
            if int(entry[0]._id) in valid_ids and int(entry[1]._id) in valid_ids
        ]
        if (
            self._implicit_canvas_ax is not None
            and int(self._implicit_canvas_ax._id) not in valid_ids
        ):
            self._implicit_canvas_ax = None
            self._implicit_canvas_hidden = False
        if (
            self._figure_patch_axes is not None
            and int(self._figure_patch_axes._id) not in valid_ids
        ):
            self._figure_patch_axes = None
            self.patches.clear()
            self.lines.clear()
            self.artists = [
                art
                for art in self.artists
                if callable(getattr(art, "get_text", None))
                and callable(getattr(art, "get_position", None))
            ]

        candidate_ids: set[int] = {ax_id}
        candidate_ids.update(self._datashade_axes.keys())
        candidate_ids.update(self._external_slots.keys())
        for _, tkey, _ in self._guide_queue:
            if tkey[0] == "axes":
                candidate_ids.add(int(tkey[1]))
        for tkey, _ in self._pending_1d_colorbars:
            if tkey[0] == "axes":
                candidate_ids.add(int(tkey[1]))

        visited_axes: list[Axes] = []
        seen_objs: set[int] = set()
        walk_stack: list[Axes] = list(self._axes)
        walk_stack.extend(self._datashade_axes.values())
        walk_stack.extend(self._live_axes_wrappers)
        if isinstance(ax, Axes):
            walk_stack.append(ax)
        while walk_stack:
            cur = walk_stack.pop()
            if id(cur) in seen_objs:
                continue
            seen_objs.add(id(cur))
            visited_axes.append(cur)
            candidate_ids.add(cur._id)
            walk_stack.extend(getattr(cur, "_insets", ()))
            walk_stack.extend(ins for ins, _ in getattr(cur, "_data_insets", ()))
            for plist in getattr(cur, "_panel_dict", {}).values():
                walk_stack.extend(plist)

        deleted_ids = {
            aid
            for aid in candidate_ids
            if aid == ax_id or not self._axes_id_exists(aid)
        }
        for cur in visited_axes:
            if cur._id in deleted_ids:
                cur._deleted = True
                self._live_axes_wrappers.discard(cur)
                cur._datashade_layers.clear()
                cur._insets.clear()
                cur._data_insets.clear()
                for plist in cur._panel_dict.values():
                    plist.clear()
            else:
                if cur._insets:
                    cur._insets = [
                        ins for ins in cur._insets if ins._id not in deleted_ids
                    ]
                if cur._data_insets:
                    cur._data_insets = [
                        (ins, box)
                        for ins, box in cur._data_insets
                        if ins._id not in deleted_ids
                    ]
                for side_k, plist in cur._panel_dict.items():
                    if plist:
                        cur._panel_dict[side_k] = [
                            p for p in plist if p._id not in deleted_ids
                        ]
        for ds_aid in deleted_ids:
            sub_ds_ax = self._datashade_axes.pop(ds_aid, None)
            if sub_ds_ax is not None and hasattr(sub_ds_ax, "_datashade_layers"):
                sub_ds_ax._datashade_layers.clear()
            self._external_slots.pop(ds_aid, None)

        for qkey in list(self._guide_queue.keys()):
            _, tkey, _ = qkey
            if tkey[0] == "axes" and tkey[1] in deleted_ids:
                slot = self._guide_queue.pop(qkey, None)
                if slot is not None:
                    for p in slot.get("proxies", ()):
                        p._bind_id(None)
        for pkey in list(self._pending_1d_colorbars.keys()):
            tkey, _ = pkey
            if tkey[0] == "axes" and tkey[1] in deleted_ids:
                slot = self._pending_1d_colorbars.pop(pkey, None)
                if slot is not None:
                    for p in slot.get("proxies", ()):
                        p._bind_id(None)

        self._handle.prune_datashade_colormaps(
            keep_colormaps=self._collect_live_datashade_colormaps()
        )

        if self._grid is not None:
            old_axes = self._grid._axes
            keep_mask = [a._id != ax_id for a in old_axes]
            self._grid._axes = [a for a, keep in zip(old_axes, keep_mask) if keep]
            if self._grid._cells is not None and len(self._grid._cells) == len(
                old_axes
            ):
                self._grid._cells = [
                    c for c, keep in zip(self._grid._cells, keep_mask) if keep
                ]
            if not self._grid._axes:
                self._grid = None
            else:
                for r in range(len(self._grid._cell_map)):
                    for c in range(len(self._grid._cell_map[r])):
                        cell_ax = self._grid._cell_map[r][c]
                        if cell_ax is not None and cell_ax._id == ax_id:
                            self._grid._cell_map[r][c] = None
                if len(self._grid._axes) != self._grid._nrows * self._grid._ncols:
                    self._grid._grid = []
                    self._grid._is_mosaic = True

    def subplot(self, *args: object, **kwargs: object) -> Axes:
        """Retrieve or create a 1-based subplot :class:`Axes` on this figure.

        Parameters
        ----------
        *args : int or SubplotSpec
            1-based subplot index, 3-digit shorthand (e.g. ``221``), ``(nrows, ncols, index)``,
            or :class:`SubplotSpec` forwarded to :meth:`add_subplot`.
        **kwargs : Any
            Projection and axes formatting options forwarded to :meth:`add_subplot`.

        Returns
        -------
        Axes
            Target subplot axes instance.
        """
        if not args and "index" in kwargs:
            args = (kwargs.pop("index"),)
        elif not args:
            args = (1,)
        return self.add_subplot(*args, **kwargs)

    def subplots(self, *args: object, **kwargs: object) -> AxesGrid:
        """Return :attr:`subplotgrid` if already populated, or create a subplot grid on this figure.

        Parameters
        ----------
        *args : Any
            Optional grid geometry arguments (``nrows``, ``ncols``, mosaic array, or
            :class:`GridSpec`) forwarded to :func:`plotato.subplots`.
        **kwargs : Any
            Layout, projection, ratio, sharing, or formatting options merged with any
            defaults stored via :func:`plotato.figure`.

        Returns
        -------
        AxesGrid
            Indexable grid container of the figure's subplots.
        """
        has_grid_args = bool(args) or any(
            k in kwargs
            for k in (
                "nrows",
                "ncols",
                "mosaic",
                "array",
                "wratios",
                "hratios",
                "width_ratios",
                "height_ratios",
                "proj",
                "projection",
            )
        )
        if not has_grid_args and self._axes:
            self._is_fresh_figure = False
            if kwargs:
                self.format(**kwargs)
            return self.subplotgrid

        sp_kw = dict(self._figure_defaults)
        sp_kw.update(kwargs)
        spec_doc = json.loads(self._handle.spec_meta_json())
        if "dpi" not in sp_kw and "dpi" in spec_doc:
            sp_kw["dpi"] = spec_doc["dpi"]
        if "backend" not in sp_kw and self._backend is not None:
            sp_kw["backend"] = self._backend
        if (
            "size_in" not in sp_kw
            and "figsize" not in sp_kw
            and "figwidth" not in sp_kw
            and "figheight" not in sp_kw
            and "refwidth" not in sp_kw
            and "refheight" not in sp_kw
            and "axwidth" not in sp_kw
            and "axheight" not in sp_kw
            and "journal" not in sp_kw
            and spec_doc.get("size_in")
        ):
            sp_kw["size_in"] = tuple(spec_doc["size_in"])
        if (
            "suptitle" not in sp_kw
            and "figtitle" not in sp_kw
            and spec_doc.get("suptitle")
        ):
            sp_kw["suptitle"] = spec_doc["suptitle"]
        if "text_mode" not in kwargs:
            if self._text_mode_explicit:
                sp_kw["text_mode"] = self._handle.get_text_mode()
            else:
                sp_kw.pop("text_mode", None)
        live_fc_exact: dict[str, object] | None = None
        if "facecolor" not in kwargs:
            live_fc = self._handle.get_figure_facecolor_override()
            if live_fc is not None:
                sp_kw["facecolor"] = live_fc
                spec_ov = spec_doc.get("theme_override")
                if isinstance(spec_ov, dict) and isinstance(
                    spec_ov.get("figure_facecolor"), dict
                ):
                    live_fc_exact = dict(spec_ov["figure_facecolor"])
            else:
                sp_kw.pop("facecolor", None)
        clear_preamble_after = False
        if "typst_preamble" not in kwargs:
            if self._typst_preamble_explicit:
                cur_pre = self._handle.get_typst_preamble()
                if cur_pre is None:
                    sp_kw.pop("typst_preamble", None)
                    clear_preamble_after = True
                else:
                    sp_kw["typst_preamble"] = cur_pre
            else:
                cur_pre = self._handle.get_typst_preamble()
                if cur_pre:
                    sp_kw["typst_preamble"] = cur_pre
                else:
                    sp_kw.pop("typst_preamble", None)

        new_fig, _ = subplots(*args, **sp_kw)
        if live_fc_exact is not None:
            new_fig._handle.apply_patch(
                json.dumps(
                    [
                        {
                            "op": "replace",
                            "path": "/theme_override/figure_facecolor",
                            "value": live_fc_exact,
                        }
                    ]
                )
            )
        if clear_preamble_after:
            new_fig.set_typst_preamble(None)
        # Clear any live arrow tracking belonging to the old replaced grid so stale
        # records can never overwrite series/patches on the replacement axes.
        for old_a in getattr(self, "_axes", ()) or ():
            if hasattr(old_a, "_fancy_arrows"):
                old_a._fancy_arrows.clear()
            if hasattr(old_a, "_custom_arrows"):
                old_a._custom_arrows.clear()
            if hasattr(old_a, "_transformed_patches"):
                old_a._transformed_patches.clear()
            if hasattr(old_a, "_blended_annotations"):
                old_a._blended_annotations.clear()
        for attr, rec_attr in (
            ("_fancy_arrow_axes", "_fancy_arrows"),
            ("_custom_arrow_axes", "_custom_arrows"),
            ("_transformed_patch_axes", "_transformed_patches"),
            ("_blended_annotation_axes", "_blended_annotations"),
        ):
            for old_a in getattr(self, attr, None) or ():
                if hasattr(old_a, rec_attr):
                    getattr(old_a, rec_attr).clear()
            setattr(self, attr, [])
        self._handle = new_fig._handle
        self._nrows = new_fig._nrows
        self._ncols = new_fig._ncols
        self._axes = new_fig._axes
        self._grid = new_fig._grid
        self._text_mode_explicit = new_fig._text_mode_explicit
        self._typst_preamble_explicit = new_fig._typst_preamble_explicit
        self._layout_options = dict(new_fig._layout_options)
        self._tight_effective = new_fig._tight_effective
        self._wspace_explicit = new_fig._wspace_explicit
        self._hspace_explicit = new_fig._hspace_explicit
        self._wspace_derived = new_fig._wspace_derived
        self._hspace_derived = new_fig._hspace_derived
        self._innerpad_pt = new_fig._innerpad_pt
        final_fc = self._handle.get_figure_facecolor_override()
        if final_fc is None:
            self._figure_defaults.pop("facecolor", None)
        else:
            self._figure_defaults["facecolor"] = final_fc
        self._refnum = new_fig._refnum
        self._refwidth_target = new_fig._refwidth_target
        self._refheight_target = new_fig._refheight_target
        self._refaspect_target = new_fig._refaspect_target
        self._refaspect_explicit = new_fig._refaspect_explicit
        self._is_fresh_figure = False
        self._added_axes = []
        self._implicit_canvas_hidden = False
        self._implicit_canvas_ax = None
        self._figure_patch_axes = None
        self._figure_axes_rects = []
        self._subplots_adjust_params = {}
        self.patches.clear()
        self.artists.clear()
        self.lines.clear()
        self._guide_queue.clear()
        self._pending_1d_colorbars.clear()
        for sub_ds_ax in self._datashade_axes.values():
            if hasattr(sub_ds_ax, "_datashade_layers"):
                sub_ds_ax._datashade_layers.clear()
        self._datashade_axes.clear()
        self._live_axes_wrappers = weakref.WeakSet(self._axes)
        for a in self._axes:
            a._figure = cast("Figure", self)
        if self._grid is not None:
            self._grid._figure = self
        if self._live_viewer is not None and self._live_viewer.is_alive():
            self._attach_live_sync()
            self._notify_live_viewer()

        return self.subplotgrid

    add_subplots = subplots
