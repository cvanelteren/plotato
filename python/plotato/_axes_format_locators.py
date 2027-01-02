"""Axes format helpers for locators, formatters, cached metadata, and theme styles."""

from __future__ import annotations

import logging

import sys
import math
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any
from ._typing import FormatterLike, LocatorLike
import numpy as np
from . import data as _mp_data
from ._axes_helpers import (
    _coerce_fontsize_pt,
    _coerce_unit_pt,
    _extract_formatter_spec,
    _extract_locator_spec,
)

if TYPE_CHECKING:
    pass

_LOGGER = logging.getLogger("plotato")


_FAST_FORMAT_KEYS: frozenset[str] = frozenset(
    {
        "title",
        "centertitle",
        "title_align",
        "xlabel",
        "ylabel",
        "zlabel",
        "xlim",
        "ylim",
        "rlim",
        "grid",
        "xgrid",
        "ygrid",
        "gridminor",
        "xgridminor",
        "ygridminor",
        "minor",
        "xminor",
        "yminor",
        "tickminor",
        "xtickminor",
        "ytickminor",
        "xreverse",
        "invert_x",
        "yreverse",
        "invert_y",
        "margin",
        "xmargin",
        "ymargin",
        "xrotation",
        "yrotation",
        "tick_rotation_x",
        "tick_rotation_y",
        "facecolor",
        "abc",
        "abcloc",
    }
)


def _coerce_single_color(val: object) -> str | None:
    """Resolve ``_coerce_single_color`` via the ``_axes_format`` facade so monkeypatching works."""
    if val is None:
        return None
    return sys.modules[f"{__package__}._axes_format"]._coerce_single_color(val)


if TYPE_CHECKING:
    from ._typing_protocols import _AxesMixinHost as _MixinBase
else:
    _MixinBase = object


class _AxesFormatLocatorsMixin(_MixinBase):
    """Axes format helpers for locators, formatters, cached metadata, and theme styles."""

    def _format_fast_apply(self, active: dict[str, object]) -> bool:
        """Fast path for common `Axes.format` calls bypassing 200-kwarg resolution."""
        fmt_basic = getattr(self._handle, "format_axes_basic", None)
        if fmt_basic is None:
            return False
        rust_kw: dict[str, object] = {}
        meta = self._format_meta

        # Titles
        title = active.get("title")
        if title is None:
            title = active.get("centertitle")
        if title is not None:
            if isinstance(title, (tuple, list)):
                ax_idx = max(0, self.number - 1)
                if ax_idx < len(title):
                    title = str(title[ax_idx])
                elif len(title) > 0:
                    title = str(title[0])
                else:
                    title = None
            if title is not None:
                title_str = str(title)
                rust_kw["title"] = title_str
                meta["title"] = title_str

        title_align = active.get("title_align")
        if title_align is not None:
            ta = str(title_align).strip().lower()
            if ta in ("l", "left"):
                meta["title_align"] = "left"
            elif ta in ("r", "right"):
                meta["title_align"] = "right"
            elif ta in ("c", "center"):
                meta["title_align"] = "center"
            rust_kw["title_align"] = title_align

        xlabel = active.get("xlabel")
        if xlabel is not None:
            rust_kw["xlabel"] = xlabel
            meta["xlabel"] = str(xlabel)
        ylabel = active.get("ylabel")
        if ylabel is not None:
            rust_kw["ylabel"] = ylabel
            meta["ylabel"] = str(ylabel)
        zlabel = active.get("zlabel")
        if zlabel is not None:
            rust_kw["zlabel"] = zlabel

        # Limits (bail out for partial None bounds, datetimes, or taylor rlim)
        xlim = active.get("xlim")
        ylim = active.get("ylim")
        rlim = active.get("rlim")
        if rlim is not None:
            if self.projection == "taylor":
                return False
            if ylim is None:
                ylim = rlim
        ix_val = active.get("invert_x")
        if ix_val is None:
            ix_val = active.get("xreverse")
        iy_val = active.get("invert_y")
        if iy_val is None:
            iy_val = active.get("yreverse")
        ix: bool | None = bool(ix_val) if ix_val is not None else None
        iy: bool | None = bool(iy_val) if iy_val is not None else None

        eff_xlim: tuple[float, float] | None = None
        if xlim is not None:
            if (
                not isinstance(xlim, (tuple, list))
                or len(xlim) != 2
                or xlim[0] is None
                or xlim[1] is None
                or not isinstance(xlim[0], (int, float, np.number))
                or not isinstance(xlim[1], (int, float, np.number))
                or isinstance(xlim[0], bool)
                or isinstance(xlim[1], bool)
            ):
                return False
            lo_x = float(xlim[0])
            hi_x = float(xlim[1])
            if math.isfinite(lo_x) and math.isfinite(hi_x):
                if lo_x > hi_x:
                    eff_xlim = (hi_x, lo_x)
                    if ix is None:
                        ix = True
                        self._invert_x = True
                        self._auto_inverted_x = True
                elif lo_x < hi_x:
                    eff_xlim = (lo_x, hi_x)
                    if ix is None:
                        ix = False
                        self._invert_x = False
                        self._auto_inverted_x = False
                        self._user_invert_x = False
                else:
                    eff_xlim = (lo_x, hi_x)
            else:
                eff_xlim = (lo_x, hi_x)
            meta["xlim"] = eff_xlim
            self._user_xlim = True
            rust_kw["xlim"] = eff_xlim

        eff_ylim: tuple[float, float] | None = None
        if ylim is not None:
            if (
                not isinstance(ylim, (tuple, list))
                or len(ylim) != 2
                or ylim[0] is None
                or ylim[1] is None
                or not isinstance(ylim[0], (int, float, np.number))
                or not isinstance(ylim[1], (int, float, np.number))
                or isinstance(ylim[0], bool)
                or isinstance(ylim[1], bool)
            ):
                return False
            lo_y = float(ylim[0])
            hi_y = float(ylim[1])
            if math.isfinite(lo_y) and math.isfinite(hi_y):
                if lo_y > hi_y:
                    eff_ylim = (hi_y, lo_y)
                    if iy is None:
                        iy = True
                        self._invert_y = True
                        self._auto_inverted_y = True
                elif lo_y < hi_y:
                    eff_ylim = (lo_y, hi_y)
                    if iy is None:
                        iy = False
                        self._invert_y = False
                        self._auto_inverted_y = False
                        self._user_invert_y = False
                else:
                    eff_ylim = (lo_y, hi_y)
            else:
                eff_ylim = (lo_y, hi_y)
            meta["ylim"] = eff_ylim
            self._user_ylim = True
            rust_kw["ylim"] = eff_ylim

        if ix_val is not None:
            self._invert_x = bool(ix_val)
            self._user_invert_x = True
            self._auto_inverted_x = False
        if iy_val is not None:
            self._invert_y = bool(iy_val)
            self._user_invert_y = True
            self._auto_inverted_y = False
        if ix is not None:
            rust_kw["invert_x"] = ix
        if iy is not None:
            rust_kw["invert_y"] = iy

        # Grids & minor ticks
        grid = active.get("grid")
        gx = active.get("xgrid")
        gy = active.get("ygrid")
        if gx is None:
            gx = grid
        if gy is None:
            gy = grid
        if gx is not None:
            rust_kw["grid_x"] = bool(gx)
        if gy is not None:
            rust_kw["grid_y"] = bool(gy)

        gridminor = active.get("gridminor")
        if gridminor is not None and self.projection == "geo":
            return False
        gmx = active.get("xgridminor")
        gmy = active.get("ygridminor")
        if gmx is None:
            gmx = gridminor
        if gmy is None:
            gmy = gridminor
        if gmx is not None:
            rust_kw["grid_minor_x"] = bool(gmx)
        if gmy is not None:
            rust_kw["grid_minor_y"] = bool(gmy)

        minor = active.get("minor")
        tickminor = active.get("tickminor")
        mx = active.get("xtickminor")
        if mx is None:
            mx = active.get("xminor")
        if mx is None:
            mx = tickminor if tickminor is not None else minor
        my = active.get("ytickminor")
        if my is None:
            my = active.get("yminor")
        if my is None:
            my = tickminor if tickminor is not None else minor
        if mx is not None:
            rust_kw["minor_ticks_x"] = bool(mx)
        if my is not None:
            rust_kw["minor_ticks_y"] = bool(my)

        # Margins, rotations, facecolor, abc
        margin = active.get("margin")
        marg_x = active.get("xmargin")
        if marg_x is None:
            marg_x = margin
        marg_y = active.get("ymargin")
        if marg_y is None:
            marg_y = margin
        if isinstance(marg_x, (int, float, np.number)):
            rust_kw["margin_x"] = float(marg_x)
        elif marg_x is not None:
            return False
        if isinstance(marg_y, (int, float, np.number)):
            rust_kw["margin_y"] = float(marg_y)
        elif marg_y is not None:
            return False

        rot_x = active.get("tick_rotation_x")
        if rot_x is None:
            rot_x = active.get("xrotation")
        rot_y = active.get("tick_rotation_y")
        if rot_y is None:
            rot_y = active.get("yrotation")
        if isinstance(rot_x, (int, float, np.number)):
            rust_kw["tick_rotation_x"] = float(rot_x)
        elif rot_x is not None:
            return False
        if isinstance(rot_y, (int, float, np.number)):
            rot_y_f = float(rot_y)
            self._yrotation = rot_y_f
            rust_kw["tick_rotation_y"] = rot_y_f
        elif rot_y is not None:
            return False

        fc = active.get("facecolor")
        if fc is not None:
            eff_fc = _coerce_single_color(fc)
            if eff_fc is not None:
                self._facecolor = str(eff_fc)
                rust_kw["facecolor"] = eff_fc

        abc = active.get("abc")
        if abc is not None:
            if abc is False:
                rust_kw["abc"] = ""
            elif abc is True:
                from .rc import rc as _rc

                rc_abc = _rc["abc"]
                rust_kw["abc"] = (
                    str(rc_abc) if isinstance(rc_abc, str) and rc_abc else "a."
                )
            else:
                rust_kw["abc"] = str(abc)
        abcloc = active.get("abcloc")
        if abcloc is not None:
            rust_kw["abcloc"] = abcloc

        fmt_basic(self._id, **rust_kw)
        if (eff_xlim is not None or eff_ylim is not None) and self._data_insets:
            self._update_data_insets()
        if (eff_xlim is not None or eff_ylim is not None) and self._datashade_layers:
            self._refresh_datashade_layers()
        return True

    def _format_resolve_ticks_locators_formatters(
        self,
        *,
        xticks: LocatorLike,
        yticks: LocatorLike,
        xticklabels: Sequence[str] | None,
        yticklabels: Sequence[str] | None,
        xlocator: LocatorLike,
        ylocator: LocatorLike,
        xformatter: FormatterLike,
        yformatter: FormatterLike,
        rlines: LocatorLike,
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
        deferred_x_formatter: Any = None
        deferred_y_formatter: Any = None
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
                    eff_xticklabels = fmt_x_obj.format_ticks(x_vals)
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
                    eff_xticklabels = fmt_x_obj.format_ticks(x_vals)
                else:
                    deferred_x_formatter = fmt_x_obj

        if eff_yticklabels is None and yformatter is not None:
            eff_y_formatter, fmt_y_obj = _extract_formatter_spec(yformatter)
            if eff_y_formatter is None and fmt_y_obj is not None:
                if eff_yticks is not None:
                    y_vals = [float(v) for v in eff_yticks]
                    eff_yticklabels = fmt_y_obj.format_ticks(y_vals)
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
                    eff_yticklabels = fmt_y_obj.format_ticks(y_vals)
                else:
                    deferred_y_formatter = fmt_y_obj

        if eff_xticks is not None and not isinstance(
            eff_xticks, (int, float, np.number)
        ):
            try:
                coerced_xt = [_mp_data.coerce_coord_scalar(v) for v in eff_xticks]
                eff_xticks = coerced_xt
                self._format_meta["xticks"] = coerced_xt
                self._reset_tick_visibility("x")
            except (OverflowError, TypeError, ValueError) as _exc:
                _LOGGER.debug(
                    "_axes_format_locators._format_resolve_ticks_locators_formatters: suppressed %s: %s",
                    type(_exc).__name__,
                    _exc,
                )
        if eff_yticks is not None and not isinstance(
            eff_yticks, (int, float, np.number)
        ):
            try:
                coerced_yt = [_mp_data.coerce_coord_scalar(v) for v in eff_yticks]
                eff_yticks = coerced_yt
                self._format_meta["yticks"] = coerced_yt
                self._reset_tick_visibility("y")
            except (OverflowError, TypeError, ValueError) as _exc:
                _LOGGER.debug(
                    "_axes_format_locators._format_resolve_ticks_locators_formatters: suppressed %s: %s",
                    type(_exc).__name__,
                    _exc,
                )
        if eff_xticklabels is not None:
            self._format_meta["xticklabels"] = list(eff_xticklabels)
            self._reset_tick_visibility("x", lines=False)
        if eff_yticklabels is not None:
            self._format_meta["yticklabels"] = list(eff_yticklabels)
            self._reset_tick_visibility("y", lines=False)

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
            "deferred_x_formatter": deferred_x_formatter,
            "deferred_y_formatter": deferred_y_formatter,
        }

    def _format_cache_meta_and_normalize_limits(
        self,
        *,
        eff_title: str | None,
        eff_title_align: str | None,
        extra_titles: dict[str, str | None],
        xlabel: str | None,
        ylabel: str | None,
        xticklabelloc: object,
        yticklabelloc: object,
        xtickloc: object,
        ytickloc: object,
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
            self._reset_tick_visibility("x", lines=False)
        if yticklabelloc is not None:
            self._format_meta["yticklabelloc"] = yticklabelloc
            self._reset_tick_visibility("y", lines=False)
        if xtickloc is not None:
            self._format_meta["xtickloc"] = xtickloc
            self._reset_tick_visibility("x", labels=False)
        if ytickloc is not None:
            self._format_meta["ytickloc"] = ytickloc
            self._reset_tick_visibility("y", labels=False)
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
    ) -> dict[str, object]:
        """Apply theme/text-mode overrides and coerce extra color/pad/width styling kwargs."""
        if (
            not extra_format_kwargs
            and facecolor is None
            and eff_axes_lw_pt is None
            and eff_lw_pt is None
        ):
            return {
                "eff_facecolor": None,
                "eff_grid_ls": None,
                "eff_grid_lw": None,
                "eff_grid_alpha": None,
                "eff_grid_color": None,
                "eff_title_weight": None,
                "eff_title_color": None,
                "eff_label_pad_x": None,
                "eff_label_pad_y": None,
                "eff_abc_size": None,
                "eff_abc_color": None,
                "eff_xtick_color": None,
                "eff_ytick_color": None,
                "eff_xticklabel_color": None,
                "eff_yticklabel_color": None,
                "eff_edgecolor": None,
                "eff_spine_lw": None,
            }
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

        ax_theme_ov: dict[str, object] = {}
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
                self._figure.set_text_mode(str(tm))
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
