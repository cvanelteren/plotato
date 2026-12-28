"""Complex layout rules JSON synchronization helper for Plotato Figure."""

from __future__ import annotations

import json
import logging
from typing import TYPE_CHECKING, Any

from ._figure_helpers import (
    _ABC_START_TEMPLATES,
    _format_abc_style,
    _parse_geo_side_flags,
)
from .axes import (
    Axes,
)

if TYPE_CHECKING:
    pass


if TYPE_CHECKING:
    from ._typing_protocols import _FigureMixinHost as _MixinBase
else:
    _MixinBase = object

_LOGGER = logging.getLogger("plotato")


class _FigureGuidesLayoutMixin(_MixinBase):
    """Complex layout rules JSON synchronization helper for Plotato Figure."""

    def _sync_complex_layout_rules_json(self) -> None:
        """Apply multi-axes ABC, geo-label, sharing, panel-clearance, and inset-margin rules."""
        try:
            spec_doc = json.loads(self._handle.to_json())
        except (AttributeError, KeyError, RuntimeError, TypeError, ValueError) as exc:
            _LOGGER.debug("Failed to decode figure spec for layout rules sync: %s", exc)
            return
        if not isinstance(spec_doc, dict):
            return
        axes_specs = spec_doc.get("axes")
        if not isinstance(axes_specs, list) or not axes_specs:
            return

        ax_by_id: dict[int, Axes] = {a._id: a for a in self._axes}
        dirty = False

        # 3. ABC deduplication (per-axes `abc="a."` -> `"a.", "b."`) & mosaic array-order ABC
        abc_cfg = spec_doc.get("abc")
        if abc_cfg is None and len(axes_specs) > 1:
            for idx, ax_spec in enumerate(axes_specs):
                if idx == 0:
                    continue
                cfg = ax_spec.get("config") or {}
                ov = cfg.get("abc_override")
                if isinstance(ov, str) and ov.strip() in _ABC_START_TEMPLATES:
                    formatted = _format_abc_style(ov.strip(), idx)
                    if formatted != ov:
                        cfg["abc_override"] = formatted
                        dirty = True
        elif isinstance(abc_cfg, dict) and abc_cfg.get("style") and len(axes_specs) > 1:
            if self._grid is not None and self._grid._is_mosaic:
                # Rust orders figure-level ABC by `(row, col)`; UltraPlot orders mosaic ABC
                # by subplot array number (creation order in `axes_specs`).
                cells_rc = [
                    (
                        int((a.get("cell") or {}).get("row", 0)),
                        int((a.get("cell") or {}).get("col", 0)),
                        i,
                    )
                    for i, a in enumerate(axes_specs)
                ]
                sorted_order = [t[2] for t in sorted(cells_rc)]
                if sorted_order != list(range(len(axes_specs))):
                    style_str = str(abc_cfg["style"])
                    abc_loc_name = str(abc_cfg.get("loc", "UpperLeftOuter"))
                    loc_to_title_key = {
                        "UpperLeftInner": "ultitle",
                        "UpperCenterInner": "uctitle",
                        "UpperRightInner": "urtitle",
                        "LowerLeftInner": "lltitle",
                        "LowerCenterInner": "lctitle",
                        "LowerRightInner": "lrtitle",
                        "UpperLeftOuter": "ltitle",
                        "UpperRightOuter": "rtitle",
                    }
                    for idx, ax_spec in enumerate(axes_specs):
                        cfg = ax_spec.setdefault("config", {})
                        if cfg.get("abc_override") is None:
                            formatted = _format_abc_style(style_str, idx)
                            # Rust's `is_abc_style_template` re-formats single-alnum templates
                            # ('a', 'A', '1') using row-major order, which would turn idx==0
                            # ("A.") into "B." when subplot 0 is not at (0, 0). Route idx==0
                            # through the matching title slot so it renders verbatim as "A.".
                            if (
                                idx == 0
                                and sorted_order[0] != 0
                                and formatted.strip() in _ABC_START_TEMPLATES
                            ):
                                title_key = loc_to_title_key.get(abc_loc_name)
                                if title_key is not None and cfg.get(title_key) is None:
                                    cfg["abc_override"] = ""
                                    cfg[title_key] = formatted
                                    dirty = True
                                else:
                                    cfg["abc_override"] = formatted
                                    dirty = True
                            else:
                                cfg["abc_override"] = formatted
                                dirty = True

        grid = spec_doc.setdefault("grid", {})
        raw_sx_lvl = grid.get("share_x_level")
        raw_sy_lvl = grid.get("share_y_level")
        sx_lvl = (
            int(raw_sx_lvl)
            if raw_sx_lvl is not None
            else (0 if str(grid.get("share_x", "Auto")) == "None" else 3)
        )
        sy_lvl = (
            int(raw_sy_lvl)
            if raw_sy_lvl is not None
            else (0 if str(grid.get("share_y", "Auto")) == "None" else 3)
        )
        border_axes = self._get_border_axes()
        top_ids = {a._id for a in border_axes.get("top", ())}
        bottom_ids = {a._id for a in border_axes.get("bottom", ())}
        left_ids = {a._id for a in border_axes.get("left", ())}
        right_ids = {a._id for a in border_axes.get("right", ())}
        cell_by_id = self._cell_map_by_id()
        spec_by_id = {int(a.get("id", -1)): a for a in axes_specs}

        # 3b. Geo projection polish:
        #   - Transparent land fill when `coast=True` without `land=True` (avoids solid black fill)
        #   - Auto-sync `ref_aspect` from zoomed rectilinear `lonlim`/`latlim`
        #   - Per-side `lonlabels`/`latlabels` propagation, `share="all"` interior culling,
        #     and right-panel latitude tick handoff (`test_geo_with_panels`).
        geo_rectilinear_names = {"PlateCarree", "Mercator"}
        ref_ax_idx = max(0, min(len(axes_specs) - 1, int(self._refnum) - 1))
        for idx, ax_spec in enumerate(axes_specs):
            proj_obj = ax_spec.get("projection")
            if not (
                isinstance(proj_obj, dict) and isinstance(proj_obj.get("Geo"), dict)
            ):
                continue
            geo = proj_obj["Geo"]
            aid = int(ax_spec.get("id", -1))
            ax_obj = ax_by_id.get(aid)

            # Coastlines without explicit land fill -> transparent land (outline only)
            if geo.get("show_coastlines") and geo.get("land_color") is None:
                geo["land_color"] = {"r": 0.0, "g": 0.0, "b": 0.0, "a": 0.0}
                dirty = True

            # Determine projection variant name
            gproj = geo.get("projection")
            gproj_name = (
                gproj
                if isinstance(gproj, str)
                else (next(iter(gproj.keys()), "") if isinstance(gproj, dict) else "")
            )
            is_rectilinear = gproj_name in geo_rectilinear_names

            # Sync grid ref_aspect from zoomed rectilinear lonlim/latlim when not user-fixed
            if (
                idx == ref_ax_idx
                and is_rectilinear
                and not self._refaspect_explicit
                and spec_doc.get("size_in") is None
            ):
                lonlim = geo.get("lonlim")
                latlim = geo.get("latlim")
                if (
                    isinstance(lonlim, (list, tuple))
                    and len(lonlim) == 2
                    and isinstance(latlim, (list, tuple))
                    and len(latlim) == 2
                ):
                    lon_span = abs(float(lonlim[1]) - float(lonlim[0]))
                    lat_span = abs(float(latlim[1]) - float(latlim[0]))
                    if lon_span > 1e-6 and lat_span > 1e-6:
                        geo_ar = max(0.25, min(4.0, lon_span / lat_span))
                        cell = ax_spec.get("cell") or {}
                        r0_c = int(cell.get("row", 0))
                        c0_c = int(cell.get("col", 0))
                        rs_c = int(cell.get("rowspan", 1))
                        cs_c = int(cell.get("colspan", 1))
                        wrs = grid.get("width_ratios") or [1.0] * max(1, self._ncols)
                        hrs = grid.get("height_ratios") or [1.0] * max(1, self._nrows)
                        wr_s = (
                            sum(
                                float(wrs[c])
                                for c in range(c0_c, min(len(wrs), c0_c + cs_c))
                            )
                            or 1.0
                        )
                        hr_s = (
                            sum(
                                float(hrs[r])
                                for r in range(r0_c, min(len(hrs), r0_c + rs_c))
                            )
                            or 1.0
                        )
                        target_ra = geo_ar * (hr_s / max(wr_s, 1e-12))
                        cur_ra = float(grid.get("ref_aspect", 1.0))
                        if abs(cur_ra - target_ra) > 1e-3:
                            grid["ref_aspect"] = target_ra
                            dirty = True

            # Per-side lonlabels / latlabels propagation & interior culling
            meta = getattr(ax_obj, "_format_meta", None) if ax_obj is not None else None
            has_raw_geo_lbls = isinstance(meta, dict) and any(
                k in meta
                for k in ("_raw_geo_labels", "_raw_geo_lonlabels", "_raw_geo_latlabels")
            )
            gl = (
                getattr(ax_obj, "gridlines_major", None) if ax_obj is not None else None
            )
            if has_raw_geo_lbls or gl is not None:
                if has_raw_geo_lbls and isinstance(meta, dict):
                    top_on, bot_on, left_on, right_on = _parse_geo_side_flags(
                        labels=meta.get("_raw_geo_labels"),
                        lonlabels=meta.get("_raw_geo_lonlabels"),
                        latlabels=meta.get("_raw_geo_latlabels"),
                    )
                else:
                    top_on = bool(getattr(gl, "top_labels", False))
                    bot_on = bool(getattr(gl, "bottom_labels", False))
                    left_on = bool(getattr(gl, "left_labels", False))
                    right_on = bool(getattr(gl, "right_labels", False))

                if len(axes_specs) > 1 and is_rectilinear:
                    if sx_lvl >= 3:
                        if top_on and aid not in top_ids:
                            top_on = False
                        if bot_on and aid not in bottom_ids:
                            bot_on = False
                    if sy_lvl >= 3:
                        if left_on and aid not in left_ids:
                            left_on = False
                        if right_on and aid not in right_ids:
                            right_on = False

                if gl is not None:
                    gl.top_labels = top_on
                    gl.bottom_labels = bot_on
                    gl.left_labels = left_on
                    gl.right_labels = right_on

                # Check if right-side lat labels should hand off to an attached right panel
                right_panels = [
                    p
                    for p in (ax_spec.get("panels") or [])
                    if isinstance(p, dict) and p.get("side") == "Right"
                ]
                if right_panels and right_on and not left_on:
                    rp = right_panels[-1]
                    rp_ax = rp.get("axes")
                    if isinstance(rp_ax, dict):
                        rp_cfg = rp_ax.setdefault("config", {})
                        if rp_cfg.get("y_tick_loc") != "Right":
                            rp_cfg["y_tick_loc"] = "Right"
                            dirty = True
                        if rp_cfg.get("y_formatter") is None:
                            rp_cfg["y_formatter"] = {
                                "Degree": {
                                    "dms": bool(geo.get("dms", False)),
                                    "is_lon": False,
                                }
                            }
                            dirty = True
                        # When a Cartesian panel attached to a GeoAxes has its own series data,
                        # unshare its y-axis in the render spec so it shows its own lat range
                        # and right-side latitude tick labels (matching UltraPlot).
                        if rp_ax.get("series") and rp.get("share", True):
                            rp["share"] = False
                            dirty = True
                        if (
                            len(axes_specs) > 1
                            and sx_lvl >= 3
                            and aid not in bottom_ids
                        ):
                            if rp_cfg.get("x_formatter") is None:
                                rp_cfg["x_formatter"] = "Null"
                                dirty = True
                    right_on = False

                if has_raw_geo_lbls or (
                    len(axes_specs) > 1
                    and is_rectilinear
                    and (sx_lvl >= 3 or sy_lvl >= 3)
                ):
                    want_lon = bool(top_on or bot_on)
                    want_lat = bool(left_on or right_on)
                    want_any = bool(want_lon or want_lat)
                    if geo.get("show_lon_labels") != want_lon:
                        geo["show_lon_labels"] = want_lon
                        dirty = True
                    if geo.get("show_lat_labels") != want_lat:
                        geo["show_lat_labels"] = want_lat
                        dirty = True
                    if geo.get("show_labels") != want_any:
                        geo["show_labels"] = want_any
                        dirty = True
                    # Sync per-side masks unless this is a polar rim with default all-around labels
                    proj_val = geo.get("projection")
                    proj_key = (
                        next(iter(proj_val.keys()), "")
                        if isinstance(proj_val, dict)
                        else str(proj_val or "")
                    )
                    is_polar_rim = (
                        "Polar" in proj_key
                        and geo.get("lonlim") is None
                        and geo.get("latlim") is None
                        and bool(geo.get("round_boundary", True))
                    )
                    if not (is_polar_rim and geo.get("lon_label_sides") is None):
                        want_lon_sides = {
                            "bottom": bool(bot_on),
                            "top": bool(top_on),
                            "left": bool(
                                (geo.get("lon_label_sides") or {}).get("left", False)
                            ),
                            "right": bool(
                                (geo.get("lon_label_sides") or {}).get("right", False)
                            ),
                        }
                        if geo.get("lon_label_sides") != want_lon_sides:
                            geo["lon_label_sides"] = want_lon_sides
                            dirty = True
                    want_lat_sides = {
                        "bottom": bool(
                            (geo.get("lat_label_sides") or {}).get("bottom", False)
                        ),
                        "top": bool(
                            (geo.get("lat_label_sides") or {}).get("top", False)
                        ),
                        "left": bool(left_on),
                        "right": bool(right_on),
                    }
                    if geo.get("lat_label_sides") != want_lat_sides:
                        geo["lat_label_sides"] = want_lat_sides
                        dirty = True

        # 4. Top/right tick-label sharing masks & share=1..4 interior xlabel/ylabel suppression
        if len(axes_specs) > 1:
            # 4a. Top x-tick-label sharing: keep limits shared (level 2) & mask non-top axes
            top_tick_axes = [
                a
                for a in axes_specs
                if (a.get("config") or {}).get("x_tick_loc") == "Top"
            ]
            if sx_lvl >= 3 and len(top_tick_axes) == len(axes_specs):
                if grid.get("share_x_level") != 2:
                    grid["share_x_level"] = 2
                    dirty = True
                for ax_spec in axes_specs:
                    aid = int(ax_spec.get("id", -1))
                    if aid not in top_ids:
                        cfg = ax_spec.setdefault("config", {})
                        if cfg.get("x_formatter") is None:
                            cfg["x_formatter"] = "Null"
                            dirty = True

            # 4b. Right y-tick-label sharing: keep limits shared (level 2) & mask non-right axes
            right_tick_axes = [
                a
                for a in axes_specs
                if (a.get("config") or {}).get("y_tick_loc") == "Right"
            ]
            if sy_lvl >= 3 and len(right_tick_axes) == len(axes_specs):
                if grid.get("share_y_level") != 2:
                    grid["share_y_level"] = 2
                    dirty = True
                for ax_spec in axes_specs:
                    aid = int(ax_spec.get("id", -1))
                    if aid not in right_ids:
                        cfg = ax_spec.setdefault("config", {})
                        if cfg.get("y_formatter") is None:
                            cfg["y_formatter"] = "Null"
                            dirty = True

            # 4c. Interior xlabel / ylabel suppression for share >= 1 (levels 1..4)
            # Keep the outer label when an interior axes has a different one.
            span_y = bool(grid.get("span_y", True))

            if sx_lvl >= 1:
                for ax_spec in axes_specs:
                    if ax_spec.get("projection", "Cartesian2D") != "Cartesian2D":
                        continue
                    aid = int(ax_spec.get("id", -1))
                    if aid in bottom_ids:
                        continue
                    cfg = ax_spec.get("config") or {}
                    xl = cfg.get("xlabel")
                    if xl is not None and str(xl).strip():
                        r, c, rs, cs = cell_by_id.get(aid, (0, 0, 1, 1))
                        best_bid: int | None = None
                        best_row = -1
                        for bid in bottom_ids:
                            br, bc, brs, bcs = cell_by_id.get(bid, (0, 0, 1, 1))
                            if bc < c + cs and bc + bcs > c and br > best_row:
                                best_row = br
                                best_bid = bid
                        bspec = (
                            spec_by_id.get(best_bid) if best_bid is not None else None
                        )
                        if (
                            bspec is not None
                            and bspec.get("projection", "Cartesian2D") != "Cartesian2D"
                        ):
                            continue
                        b_xl = (
                            (bspec.get("config") or {}).get("xlabel")
                            if bspec is not None
                            else None
                        )
                        if b_xl is None or not str(b_xl).strip():
                            continue
                        cfg["xlabel"] = None
                        ax_obj = ax_by_id.get(aid)
                        if ax_obj is not None:
                            ax_obj._xlabel_visible = False
                        dirty = True

            if sy_lvl >= 1:
                for ax_spec in axes_specs:
                    if ax_spec.get("projection", "Cartesian2D") != "Cartesian2D":
                        continue
                    aid = int(ax_spec.get("id", -1))
                    if aid in left_ids:
                        continue
                    cfg = ax_spec.get("config") or {}
                    yl = cfg.get("ylabel")
                    if yl is not None and str(yl).strip():
                        r, c, rs, cs = cell_by_id.get(aid, (0, 0, 1, 1))
                        best_lid: int | None = None
                        best_col = 10**9
                        for lid in left_ids:
                            lr, lc, lrs, lcs = cell_by_id.get(lid, (0, 0, 1, 1))
                            if lr < r + rs and lr + lrs > r and lc < best_col:
                                best_col = lc
                                best_lid = lid
                        lspec = (
                            spec_by_id.get(best_lid) if best_lid is not None else None
                        )
                        if (
                            lspec is not None
                            and lspec.get("projection", "Cartesian2D") != "Cartesian2D"
                        ):
                            continue
                        l_yl = (
                            (lspec.get("config") or {}).get("ylabel")
                            if lspec is not None
                            else None
                        )
                        if l_yl is None or not str(l_yl).strip():
                            continue
                        cfg["ylabel"] = None
                        ax_obj = ax_by_id.get(aid)
                        if ax_obj is not None:
                            ax_obj._ylabel_visible = False
                        dirty = True

            # 4d. Mosaic heterogeneous-rowspan ylabel preservation:
            # Rust's `detect_span_labels` suppresses `ylabel` whenever ANY overlapping-row
            # axes exists to the left (even with a different rowspan, e.g. `[[2,1,4],[2,3,5]]`).
            # When `span_y=False` and `sy_lvl >= 1`, apply exact `(row, rowspan)` y-sharing
            # in Python and disable Rust's overlapping-row ylabel cull so border axes like
            # `A.` and `C.` keep their aligned ylabels.
            if (
                self._grid is not None
                and self._grid._is_mosaic
                and not span_y
                and sy_lvl >= 1
            ):
                needs_rowspan_y_preserve = False
                for ax_spec in axes_specs:
                    aid = int(ax_spec.get("id", -1))
                    if aid not in left_ids:
                        continue
                    yl = (ax_spec.get("config") or {}).get("ylabel")
                    if not (isinstance(yl, str) and yl.strip()):
                        continue
                    r, c, rs, _cs = cell_by_id.get(aid, (0, 0, 1, 1))
                    for other in axes_specs:
                        oid = int(other.get("id", -1))
                        if oid == aid:
                            continue
                        or_, oc, ors, ocs = cell_by_id.get(oid, (0, 0, 1, 1))
                        oyl = (other.get("config") or {}).get("ylabel")
                        if (
                            isinstance(oyl, str)
                            and oyl.strip()
                            and oc + ocs <= c
                            and or_ < r + rs
                            and or_ + ors > r
                            and not (or_ == r and ors == rs)
                        ):
                            needs_rowspan_y_preserve = True
                            break
                    if needs_rowspan_y_preserve:
                        break

                if needs_rowspan_y_preserve:
                    by_row_span: dict[
                        tuple[int, int], list[tuple[int, dict[str, Any]]]
                    ] = {}
                    for ax_spec in axes_specs:
                        if ax_spec.get("projection") != "Cartesian2D":
                            continue
                        aid = int(ax_spec.get("id", -1))
                        r, c, rs, _cs = cell_by_id.get(aid, (0, 0, 1, 1))
                        by_row_span.setdefault((r, rs), []).append((c, ax_spec))
                    for group in by_row_span.values():
                        if len(group) < 2:
                            continue
                        group.sort(key=lambda t: t[0])
                        shared_ylim = None
                        for _c, g_ax in group:
                            glim = (g_ax.get("config") or {}).get("ylim")
                            if glim is not None:
                                shared_ylim = glim
                                break
                        for g_idx, (_c, g_ax) in enumerate(group):
                            gcfg = g_ax.setdefault("config", {})
                            if (
                                sy_lvl >= 2
                                and shared_ylim is not None
                                and gcfg.get("ylim") is None
                            ):
                                gcfg["ylim"] = shared_ylim
                                dirty = True
                            if g_idx > 0:
                                if gcfg.get("ylabel") is not None:
                                    gcfg["ylabel"] = None
                                    dirty = True
                                if sy_lvl >= 3 and gcfg.get("y_formatter") is None:
                                    gcfg["y_formatter"] = "Null"
                                    dirty = True
                    grid["share_y_level"] = 0
                    grid["share_y"] = "None"
                    sy_lvl = 0
                    dirty = True

        # 5. Unshared Left/Bottom panel clearance for host `ylabel` / `xlabel`
        # Rust's `compute_panel_gap_pt` reserves `ytick_space` / `xtick_space` for unshared
        # panels but omits `ylabel_space` / `xlabel_space`, causing host axis labels to collide
        # with unshared left/bottom panels (`test_panels_without_sharing_1`, `test_align_labels`).
        for ax_spec in axes_specs:
            panels = ax_spec.get("panels")
            if not isinstance(panels, list) or not panels:
                continue
            aid = int(ax_spec.get("id", -1))
            cfg = ax_spec.get("config") or {}
            has_ylabel = isinstance(cfg.get("ylabel"), str) and bool(
                cfg["ylabel"].strip()
            )
            keeps_ylabel = has_ylabel and (
                len(axes_specs) == 1 or sy_lvl == 0 or aid in left_ids
            )
            has_xlabel = isinstance(cfg.get("xlabel"), str) and bool(
                cfg["xlabel"].strip()
            )
            keeps_xlabel = has_xlabel and (
                len(axes_specs) == 1 or sx_lvl == 0 or aid in bottom_ids
            )
            for panel in panels:
                if not isinstance(panel, dict) or panel.get("share", True):
                    continue
                cur_pad = float(panel.get("pad_pt", 0.0))
                if cur_pad <= 0.0:
                    continue
                if (
                    panel.get("side") == "Left"
                    and keeps_ylabel
                    and cfg.get("y_tick_loc") != "Right"
                ):
                    min_gap = 38.0
                    if cur_pad < min_gap:
                        panel["pad_pt"] = min_gap
                        dirty = True
                elif (
                    panel.get("side") == "Bottom"
                    and keeps_xlabel
                    and cfg.get("x_tick_loc") != "Top"
                ):
                    min_gap = 34.0
                    if cur_pad < min_gap:
                        panel["pad_pt"] = min_gap
                        dirty = True

        # 6. Overhanging inset margin expansion (`test_auto_legend` inset at `(-0.2, 0.8, 0.5, 0.5)`)
        ref_w_pt = float(grid.get("ref_width_in", 2.7)) * 72.0
        ref_ar = max(1e-3, float(grid.get("ref_aspect", 1.0)))
        ref_h_pt = ref_w_pt / ref_ar
        wrs_g = grid.get("width_ratios") or [1.0] * max(1, self._ncols)
        hrs_g = grid.get("height_ratios") or [1.0] * max(1, self._nrows)
        req_left = float(
            grid.get("left_pad_pt")
            if grid.get("left_pad_pt") is not None
            else grid.get("outer_pad_pt", 4.5)
        )
        req_right = float(
            grid.get("right_pad_pt")
            if grid.get("right_pad_pt") is not None
            else grid.get("outer_pad_pt", 4.5)
        )
        req_top = float(
            grid.get("top_pad_pt")
            if grid.get("top_pad_pt") is not None
            else grid.get("outer_pad_pt", 4.5)
        )
        req_bottom = float(
            grid.get("bottom_pad_pt")
            if grid.get("bottom_pad_pt") is not None
            else grid.get("outer_pad_pt", 4.5)
        )
        orig_pads = (req_left, req_right, req_top, req_bottom)
        for ax_spec in axes_specs:
            insets = ax_spec.get("insets")
            if not isinstance(insets, list) or not insets:
                continue
            aid = int(ax_spec.get("id", -1))
            r, c, rs, cs = cell_by_id.get(aid, (0, 0, 1, 1))
            host_w_pt = ref_w_pt * (
                sum(float(wrs_g[cc]) for cc in range(c, min(len(wrs_g), c + cs))) or 1.0
            )
            host_h_pt = ref_h_pt * (
                sum(float(hrs_g[rr]) for rr in range(r, min(len(hrs_g), r + rs))) or 1.0
            )
            for ins in insets:
                if isinstance(ins, dict) and ins.get("bounds_in_figure"):
                    continue
                bf = ins.get("bounds_frac") if isinstance(ins, dict) else None
                if not (isinstance(bf, (list, tuple)) and len(bf) == 4):
                    continue
                bx, by, bw, bh = (float(v) for v in bf)
                if bx < 0.0 and (aid in left_ids or len(axes_specs) == 1):
                    # Subtract ~18 pt already reserved by host's left ytick gutter, add ~24 pt for inset's own yticks
                    need_l = (-bx) * host_w_pt + 14.0
                    req_left = max(req_left, need_l)
                if bx + bw > 1.0 and (aid in right_ids or len(axes_specs) == 1):
                    need_r = (bx + bw - 1.0) * host_w_pt + 8.0
                    req_right = max(req_right, need_r)
                if by + bh > 1.0 and (aid in top_ids or len(axes_specs) == 1):
                    need_t = (by + bh - 1.0) * host_h_pt + 8.0
                    req_top = max(req_top, need_t)
                if by < 0.0 and (aid in bottom_ids or len(axes_specs) == 1):
                    need_b = (-by) * host_h_pt + 14.0
                    req_bottom = max(req_bottom, need_b)
        if (req_left, req_right, req_top, req_bottom) != orig_pads:
            if req_left > orig_pads[0]:
                grid["left_pad_pt"] = req_left
            if req_right > orig_pads[1]:
                grid["right_pad_pt"] = req_right
            if req_top > orig_pads[2]:
                grid["top_pad_pt"] = req_top
            if req_bottom > orig_pads[3]:
                grid["bottom_pad_pt"] = req_bottom
            dirty = True

        if dirty:
            self._handle.restore_from_json(json.dumps(spec_doc))
