"""Render spec synchronization, datashade colormaps, and target size solver helpers."""

from __future__ import annotations

import json
import logging
from typing import TYPE_CHECKING, cast


if TYPE_CHECKING:
    from .figure import Figure

    pass


if TYPE_CHECKING:
    from ._typing_protocols import _FigureMixinHost as _MixinBase
else:
    _MixinBase = object

_LOGGER = logging.getLogger("plotato")


class _FigureGuidesSyncMixin(_MixinBase):
    """Render spec synchronization, datashade colormaps, and target size solver helpers."""

    def _sync_spec_for_render(self) -> None:
        """Synchronize Python-side format metadata, ABC templates, and sharing masks into Rust `FigureSpec`."""
        # 0. Propagate post-hoc mutations on live `_TextProxy` objects (including figure-only texts)
        if getattr(self, "_dirty_text_proxies", None):
            from ._axes_helpers_text_sync import _sync_dirty_text_proxies_in_spec

            _sync_dirty_text_proxies_in_spec(self)

        if not self._axes:
            return

        # 0b. Synchronize scoped sharex/sharey linked groups for auto-scaled axes
        has_scoped_share = any(
            getattr(a, "_sharex_group", None) or getattr(a, "_sharey_group", None)
            for a in self._axes
        )
        if has_scoped_share:
            # Clear any transient auto-shared limits applied during a prior render
            # so layout_json() computes unconstrained bounds from current data.
            stale_auto: list[tuple[int, bool, bool]] = []
            for a in self._axes:
                clr_x = bool(
                    getattr(a, "_auto_shared_xlim_applied", False)
                    and not getattr(a, "_user_xlim", False)
                )
                clr_y = bool(
                    getattr(a, "_auto_shared_ylim_applied", False)
                    and not getattr(a, "_user_ylim", False)
                )
                if clr_x or clr_y:
                    stale_auto.append((int(a._id), clr_x, clr_y))
            if stale_auto:
                try:
                    spec_reset = json.loads(self._handle.to_json())
                    from ._spec_tree import find_axes_spec as _find_ax_spec

                    reset_dirty = False
                    for aid, clr_x, clr_y in stale_auto:
                        ax_sp = _find_ax_spec(spec_reset, aid)
                        if isinstance(ax_sp, dict):
                            cfg_sp = ax_sp.get("config")
                            if isinstance(cfg_sp, dict):
                                if clr_x and cfg_sp.get("xlim") is not None:
                                    cfg_sp["xlim"] = None
                                    reset_dirty = True
                                if clr_y and cfg_sp.get("ylim") is not None:
                                    cfg_sp["ylim"] = None
                                    reset_dirty = True
                    if reset_dirty:
                        self._handle.restore_from_json(json.dumps(spec_reset))
                except (
                    AttributeError,
                    KeyError,
                    RuntimeError,
                    TypeError,
                    ValueError,
                ) as exc:
                    _LOGGER.debug(
                        "Failed to reset transient auto-shared limits: %s", exc
                    )
            try:
                share_lay = json.loads(self._handle.layout_json())
                from ._axes_helpers import _find_axes_layout_entry
            except (
                AttributeError,
                KeyError,
                RuntimeError,
                TypeError,
                ValueError,
            ) as exc:
                _LOGGER.debug("Failed to read layout_json for scoped sharing: %s", exc)
                share_lay = None
                _find_axes_layout_entry = None  # type: ignore[assignment]
            if share_lay is not None and _find_axes_layout_entry is not None:
                seen_groups: set[tuple[str, int]] = set()
                for a in self._axes:
                    for axis, bounds_key, user_attr, auto_attr in (
                        ("x", "x_bounds", "_user_xlim", "_auto_shared_xlim_applied"),
                        ("y", "y_bounds", "_user_ylim", "_auto_shared_ylim_applied"),
                    ):
                        grp = getattr(a, f"_share{axis}_group", None)
                        if not grp or len(grp) < 2:
                            continue
                        gkey = (axis, id(grp))
                        if gkey in seen_groups:
                            continue
                        seen_groups.add(gkey)
                        if any(getattr(m, user_attr, False) for m in grp):
                            for m in grp:
                                setattr(m, auto_attr, False)
                            continue
                        lo_vals: list[float] = []
                        hi_vals: list[float] = []
                        for m in grp:
                            entry = _find_axes_layout_entry(share_lay, int(m._id))
                            if entry is not None and bounds_key in entry:
                                b = entry[bounds_key]
                                lo_vals.append(float(b[0]))
                                hi_vals.append(float(b[1]))
                        if lo_vals and hi_vals:
                            uni = (min(lo_vals), max(hi_vals))
                            for m in grp:
                                if axis == "x":
                                    self._handle.format_axes(int(m._id), xlim=uni)
                                else:
                                    self._handle.format_axes(int(m._id), ylim=uni)
                                setattr(m, auto_attr, True)

        # 1. Propagate suptitle/figtitle set via `ax.format(..., suptitle=...)` via typed setter
        if not self._handle.has_suptitle():
            for a in self._axes:
                meta = getattr(a, "_format_meta", None)
                if isinstance(meta, dict):
                    st = meta.get("suptitle", meta.get("figtitle"))
                    if st is not None and str(st):
                        self._handle.set_suptitle(str(st))
                        break

        # 2. Propagate per-axes `xticklabelloc` / `yticklabelloc` via `spec_meta_json()` + typed `format_axes`
        tick_label_loc_axes = [
            a
            for a in self._axes
            if isinstance(getattr(a, "_format_meta", None), dict)
            and (
                a._format_meta.get("xticklabelloc") is not None
                or a._format_meta.get("yticklabelloc") is not None
            )
        ]
        if tick_label_loc_axes:
            try:
                meta_doc = json.loads(self._handle.spec_meta_json())
            except (
                AttributeError,
                KeyError,
                RuntimeError,
                TypeError,
                ValueError,
            ) as exc:
                _LOGGER.debug(
                    "Failed to read spec_meta_json for tick label sync: %s", exc
                )
                meta_doc = None
            if isinstance(meta_doc, dict) and isinstance(meta_doc.get("axes"), list):
                meta_by_id = {
                    int(ax_s.get("id", -1)): ax_s
                    for ax_s in meta_doc["axes"]
                    if isinstance(ax_s, dict)
                }
                xtl_map = {
                    "t": "top",
                    "top": "top",
                    "b": "bottom",
                    "bottom": "bottom",
                    "both": "both",
                    "all": "both",
                    "neither": "neither",
                    "none": "neither",
                    "off": "neither",
                    "false": "neither",
                    "": "neither",
                }
                ytl_map = {
                    "l": "left",
                    "left": "left",
                    "r": "right",
                    "right": "right",
                    "both": "both",
                    "all": "both",
                    "neither": "neither",
                    "none": "neither",
                    "off": "neither",
                    "false": "neither",
                    "": "neither",
                }
                for a in tick_label_loc_axes:
                    ax_spec = meta_by_id.get(int(a._id))
                    if ax_spec is None:
                        continue
                    cfg = ax_spec.get("config") or {}
                    meta = a._format_meta
                    fmt_kw = {}
                    xtl = meta.get("xticklabelloc")
                    if xtl is not None and cfg.get("xtick_label_loc") is None:
                        xtl_s = (
                            str(xtl).strip().lower()
                            if not isinstance(xtl, bool)
                            else ("bottom" if xtl else "neither")
                        )
                        mapped_x = xtl_map.get(xtl_s)
                        if mapped_x is not None:
                            fmt_kw["xtick_label_loc"] = mapped_x
                            if mapped_x == "top" and cfg.get("x_tick_loc") is None:
                                fmt_kw["x_tick_loc"] = "top"
                    ytl = meta.get("yticklabelloc")
                    if ytl is not None and cfg.get("ytick_label_loc") is None:
                        ytl_s = (
                            str(ytl).strip().lower()
                            if not isinstance(ytl, bool)
                            else ("left" if ytl else "neither")
                        )
                        mapped_y = ytl_map.get(ytl_s)
                        if mapped_y is not None:
                            fmt_kw["ytick_label_loc"] = mapped_y
                            if mapped_y == "right" and cfg.get("y_tick_loc") is None:
                                fmt_kw["y_tick_loc"] = "right"
                    if fmt_kw:
                        self._handle.format_axes(int(a._id), **fmt_kw)

        # Fast path: apply cheap in-place Rust fixups and check whether sections 3..6
        # (ABC / geo labels / sharing / panels / insets) require a JSON spec pass.
        py_needs_json = False
        for a in self._axes:
            meta = getattr(a, "_format_meta", None)
            if isinstance(meta, dict) and (
                "_raw_geo_labels" in meta
                or "_raw_geo_lonlabels" in meta
                or "_raw_geo_latlabels" in meta
            ):
                py_needs_json = True
                break
            gl = getattr(a, "_gridlines_major", None)
            if gl is not None and (
                gl.right_labels
                or (
                    len(self._axes) > 1
                    and (gl.top_labels or gl.bottom_labels or gl.left_labels)
                )
            ):
                py_needs_json = True
                break

        is_mosaic = bool(self._grid is not None and self._grid._is_mosaic)
        rust_needs_json = bool(self._handle.apply_fast_render_sync(is_mosaic))
        if py_needs_json or rust_needs_json:
            self._sync_complex_layout_rules_json()

        # 6b. Sync data-coordinate LineCollection mutations FIRST so autolimits
        # settle before layout-dependent arrows, blended labels, and transformed collections.
        has_live_collections = bool(
            getattr(self, "_live_collection_axes", None)
            or any(getattr(a, "_live_line_collections", None) for a in self._axes)
        )
        if has_live_collections:
            from ._patches_collections import sync_line_collections_in_spec

            sync_line_collections_in_spec(self, phase="data")

        # 7. Refresh custom styled arrows in place via `spec_meta_json()` + typed patch setters
        if getattr(self, "_custom_arrow_axes", None) or any(
            getattr(a, "_custom_arrows", None) for a in self._axes
        ):
            from .annotate_helpers import sync_custom_arrows_in_handle

            arrow_meta_doc = json.loads(self._handle.spec_meta_json())
            sync_custom_arrows_in_handle(cast("Figure", self), arrow_meta_doc)

        # 8. Refresh live FancyArrowPatch geometry in place via `spec_meta_json()` + typed patch setters
        if getattr(self, "_fancy_arrow_axes", None) or any(
            getattr(a, "_fancy_arrows", None) for a in self._axes
        ):
            from .patches import sync_fancy_arrows_in_handle

            fa_meta_doc = json.loads(self._handle.spec_meta_json())
            sync_fancy_arrows_in_handle(cast("Figure", self), fa_meta_doc)

        # 9. Refresh blended-transform annotations (get_xaxis_transform / get_yaxis_transform)
        if getattr(self, "_blended_annotation_axes", None) or any(
            getattr(a, "_blended_annotations", None) for a in self._axes
        ):
            from .annotate_helpers import sync_blended_annotations_in_spec

            ba_spec_doc = json.loads(self._handle.to_json())
            if sync_blended_annotations_in_spec(cast("Figure", self), ba_spec_doc):
                self._handle.restore_from_json(json.dumps(ba_spec_doc))

        # 10. Refresh non-data-transform patches & lines (transAxes / transFigure / blended)
        if getattr(self, "_transformed_patch_axes", None) or any(
            getattr(a, "_transformed_patches", None) for a in self._axes
        ):
            from .patches import sync_transformed_patches_in_spec

            tp_spec_doc = json.loads(self._handle.to_json())
            if sync_transformed_patches_in_spec(cast("Figure", self), tp_spec_doc):
                self._handle.restore_from_json(json.dumps(tp_spec_doc))

        # 11. Refresh transformed LineCollection artists (transAxes / transFigure / blended)
        # AFTER data-space bounds and limits are finalized so first and second exports match.
        if has_live_collections:
            from ._patches_collections import sync_line_collections_in_spec

            sync_line_collections_in_spec(self, phase="transformed")

    def _collect_live_datashade_colormaps(self) -> list[str]:
        """Return `__datashade_*` colormap names referenced by queued guides and live datashade layer inputs."""
        keep: list[str] = []
        for (guide_kind, _target_key, _loc), slot in self._guide_queue.items():
            if guide_kind == "colorbar":
                cm = slot.get("kw", {}).get("colormap")
                if isinstance(cm, str) and cm.strip().lower().startswith(
                    "__datashade_"
                ):
                    keep.append(cm)
        for slot in self._pending_1d_colorbars.values():
            cm = slot.get("kw", {}).get("colormap")
            if isinstance(cm, str) and cm.strip().lower().startswith("__datashade_"):
                keep.append(cm)
        for ax in self._datashade_axes.values():
            for layer in getattr(ax, "_datashade_layers", ()):
                cm = layer.get("cmap")
                if isinstance(cm, str) and cm.strip().lower().startswith(
                    "__datashade_"
                ):
                    keep.append(cm)
        return keep

    def _flush_guide_queue(self) -> None:
        if getattr(self, "_has_streams", False):
            raw = getattr(self._handle, "_raw", self._handle)
            raw.stream_sync(None)
        if self._guide_queue:
            pending = list(self._guide_queue.items())
            for qkey, slot in pending:
                guide_kind, target_key, _ = qkey
                if guide_kind == "legend":
                    self._flush_legend_slot(target_key, slot)
                elif guide_kind == "colorbar":
                    cb_id = self._emit_colorbar_from_kw(target_key, slot["kw"])
                    for p in slot.get("proxies", ()):
                        p._bind_id(cb_id)
                self._guide_queue.pop(qkey, None)
        if self._pending_1d_colorbars:
            pending_1d = list(self._pending_1d_colorbars.items())
            for pkey, slot in pending_1d:
                target_key, _ = pkey
                self._flush_1d_colorbar_slot(target_key, slot)
                self._pending_1d_colorbars.pop(pkey, None)
        self._sync_spec_for_render()
        # For spanning mosaic reference subplots with explicit `refwidth`, solve figure
        # dimensions automatically so the spanning ref subplot preserves exact `refaspect`
        # (compensating for inter-row/inter-column spacing inside the spanned cell).
        if (
            self._refwidth_target is not None
            and self._refwidth_target > 0.0
            and self._grid is not None
            and self._grid._is_mosaic
            and 1 <= self._refnum <= len(self._axes)
        ):
            ref_ax = self._axes[self._refnum - 1]
            r, c, rs, cs = self._cell_map_by_id().get(ref_ax._id, (0, 0, 1, 1))
            if rs > 1 or cs > 1:
                self._solve_ref_target_size()

    def _solve_ref_target_size(self) -> None:
        """Iteratively solve figure `(w, h)` so the reference subplot hits `(_refwidth_target, _refheight_target)`."""
        if not (
            self._refwidth_target is not None
            and self._refwidth_target > 0.0
            and 1 <= self._refnum <= len(self._axes)
        ):
            return
        ref_id = self._axes[self._refnum - 1]._id
        target_w = float(self._refwidth_target)
        target_h = (
            float(self._refheight_target)
            if self._refheight_target is not None and self._refheight_target > 0.0
            else (target_w / max(float(self._refaspect_target), 1e-6))
        )

        def _measure() -> tuple[float, float, float, float] | None:
            layout = json.loads(self._handle.layout_json())
            fw = float(layout.get("figure_width_pt", 0.0)) / 72.0
            fh = float(layout.get("figure_height_pt", 0.0)) / 72.0
            for ax_item in layout.get("axes", ()):
                if ax_item.get("axes_id") == ref_id:
                    pb = ax_item.get("plot_box")
                    if isinstance(pb, dict) and fw > 0.0 and fh > 0.0:
                        return (
                            fw,
                            fh,
                            float(pb.get("width", 0.0)) / 72.0,
                            float(pb.get("height", 0.0)) / 72.0,
                        )
            return None

        m0 = _measure()
        if m0 is None:
            return
        fw0, fh0, rw0, rh0 = m0
        need_w = rw0 > 1e-6 and abs(target_w - rw0) > 1e-4 * target_w
        need_h = rh0 > 1e-6 and abs(target_h - rh0) > 1e-4 * target_h
        if not (need_w or need_h):
            return
        fw1 = max(0.5, fw0 * (target_w / rw0)) if need_w else fw0
        fh1 = max(0.5, fh0 * (target_h / rh0)) if need_h else fh0
        self._handle.set_size_in(fw1, fh1)
        prev_fw, prev_fh, prev_rw, prev_rh = fw0, fh0, rw0, rh0
        for _ in range(12):
            m1 = _measure()
            if m1 is None:
                break
            cur_fw, cur_fh, rw1, rh1 = m1
            w_ok = abs(target_w - rw1) <= 1e-4 * target_w
            h_ok = abs(target_h - rh1) <= 1e-4 * target_h
            if w_ok and h_ok:
                break
            if w_ok:
                next_fw = cur_fw
            else:
                dw = rw1 - prev_rw
                if abs(dw) > 1e-7 and abs(cur_fw - prev_fw) > 1e-7:
                    next_fw = cur_fw + (target_w - rw1) * ((cur_fw - prev_fw) / dw)
                else:
                    next_fw = cur_fw + (target_w - rw1)
            if h_ok:
                next_fh = cur_fh
            else:
                dh = rh1 - prev_rh
                if abs(dh) > 1e-7 and abs(cur_fh - prev_fh) > 1e-7:
                    next_fh = cur_fh + (target_h - rh1) * ((cur_fh - prev_fh) / dh)
                else:
                    next_fh = cur_fh + (target_h - rh1)
            next_fw = max(0.5, min(200.0, next_fw))
            next_fh = max(0.5, min(200.0, next_fh))
            prev_fw, prev_fh, prev_rw, prev_rh = cur_fw, cur_fh, rw1, rh1
            self._handle.set_size_in(next_fw, next_fh)
