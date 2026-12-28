"""Axes format helpers for spines, ticks, grids, scales, and limits."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any
from ._typing import ScaleLike
from . import data as _mp_data
from ._axes_helpers import (
    _coerce_unit_pt,
    _normalize_spine_loc_for_rust,
    _normalize_tick_loc_for_rust,
    _normalize_tick_side_for_rust,
)

if TYPE_CHECKING:
    pass


if TYPE_CHECKING:
    from ._typing_protocols import _AxesMixinHost as _MixinBase
else:
    _MixinBase = object


class _AxesFormatSpinesMixin(_MixinBase):
    """Axes format helpers for spines, ticks, grids, scales, and limits."""

    def _format_resolve_spines_and_tick_locs(
        self,
        *,
        spines: object,
        xloc: object,
        yloc: object,
        xspineloc: object,
        yspineloc: object,
        xtickloc: object,
        ytickloc: object,
        xticklabelloc: object,
        yticklabelloc: object,
        ticklabelloc: object,
    ) -> dict[str, object]:
        """Resolve spine visibility, offset spine tuples, and tick/label locations."""
        if (
            spines is None
            and xloc is None
            and yloc is None
            and xspineloc is None
            and yspineloc is None
            and xtickloc is None
            and ytickloc is None
            and xticklabelloc is None
            and yticklabelloc is None
            and ticklabelloc is None
        ):
            return {
                "spines": None,
                "rust_x_tick_loc": None,
                "rust_y_tick_loc": None,
                "rust_xtick_loc": None,
                "rust_ytick_loc": None,
                "rust_xtick_label_loc": None,
                "rust_ytick_label_loc": None,
                "rust_x_spine_loc": None,
                "rust_y_spine_loc": None,
                "pending_spine_offsets": [],
                "hide_x_ticks": False,
                "hide_y_ticks": False,
            }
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
        spines: object,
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
    ) -> dict[str, object]:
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
        xscale: ScaleLike,
        yscale: ScaleLike,
        zscale: ScaleLike,
        xreverse: bool | None,
        invert_x: bool | None,
        yreverse: bool | None,
        invert_y: bool | None,
        get_ax_layout: Any,
    ) -> dict[str, object]:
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
