"""Auto-layout, `subplots_adjust`, gridspec, and axis-sharing methods for Plotato Figure."""

from __future__ import annotations

import json
import logging
import math
from typing import Any, TYPE_CHECKING, cast


from ._figure_helpers import (
    _parse_share_arg,
)
from ._plotato import FigureHandle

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


class _FigureCoreLayoutMixin(_MixinBase):
    """Auto-layout, `subplots_adjust`, gridspec, and axis-sharing methods for Plotato Figure."""

    def auto_layout(self) -> Figure:
        """Flush queued guides and solve figure layout, preserving explicit ``refwidth`` and ``refaspect``.

        Returns
        -------
        Figure
            ``self`` for method chaining.
        """
        self._flush_guide_queue()
        if (
            self._refwidth_target is not None
            and self._refwidth_target > 0.0
            and 1 <= self._refnum <= len(self._axes)
        ):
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
            if m0 is not None:
                fw0, fh0, rw0, rh0 = m0
                need_w = rw0 > 1e-6 and abs(target_w - rw0) > 1e-4 * target_w
                need_h = rh0 > 1e-6 and abs(target_h - rh0) > 1e-4 * target_h
                if need_w or need_h:
                    # Independently solve figure width (for refwidth) and figure height
                    # (for refheight = refwidth / refaspect) so attached panels never
                    # squash rows vertically when adjusting width.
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
                                next_fw = cur_fw + (target_w - rw1) * (
                                    (cur_fw - prev_fw) / dw
                                )
                            else:
                                next_fw = cur_fw + (target_w - rw1)
                        if h_ok:
                            next_fh = cur_fh
                        else:
                            dh = rh1 - prev_rh
                            if abs(dh) > 1e-7 and abs(cur_fh - prev_fh) > 1e-7:
                                next_fh = cur_fh + (target_h - rh1) * (
                                    (cur_fh - prev_fh) / dh
                                )
                            else:
                                next_fh = cur_fh + (target_h - rh1)
                        next_fw = max(0.5, min(200.0, next_fw))
                        next_fh = max(0.5, min(200.0, next_fh))
                        prev_fw, prev_fh, prev_rw, prev_rh = cur_fw, cur_fh, rw1, rh1
                        self._handle.set_size_in(next_fw, next_fh)
        self._handle.layout_json()
        return cast("Figure", self)

    def subplots_adjust(
        self,
        left: float | None = None,
        bottom: float | None = None,
        right: float | None = None,
        top: float | None = None,
        wspace: float | None = None,
        hspace: float | None = None,
    ) -> Figure:
        """Adjust subplot outer margins and inter-axes spacing using Matplotlib conventions.

        Parameters
        ----------
        left, right, bottom, top : float, optional
            Subplot region bounds as fractions of figure width/height in ``[0, 1]``
            (with ``left < right`` and ``bottom < top``).
        wspace, hspace : float, optional
            Horizontal/vertical gap between subplots as non-negative fractions of the
            average subplot width/height.

        Returns
        -------
        Figure
            This figure for method chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> x = np.linspace(0.0, 6.0, 50)
        >>> fig, axs = plt.subplots(1, 2, figsize=(8.0, 3.5))
        >>> axs[0].plot(x, np.sin(x)); axs[1].plot(x, np.cos(x))
        >>> fig.subplots_adjust(left=0.1, right=0.95, wspace=0.35)
        >>> assert len(fig.to_svg()) > 0
        """
        if all(v is None for v in (left, bottom, right, top, wspace, hspace)):
            return cast("Figure", self)

        def _check_finite(val: float, name: str) -> float:
            if isinstance(val, bool):
                raise TypeError(f"{name} must be a real number, not bool")
            f = float(val)
            if not math.isfinite(f):
                raise ValueError(f"{name} must be finite, got {val!r}")
            return f

        vals: dict[str, float] = {}
        if left is not None:
            lf = _check_finite(left, "left")
            if not (0.0 <= lf < 1.0):
                raise ValueError(f"left must be in [0, 1), got {lf}")
            vals["left"] = lf
        if right is not None:
            rf = _check_finite(right, "right")
            if not (0.0 < rf <= 1.0):
                raise ValueError(f"right must be in (0, 1], got {rf}")
            vals["right"] = rf
        if bottom is not None:
            bf = _check_finite(bottom, "bottom")
            if not (0.0 <= bf < 1.0):
                raise ValueError(f"bottom must be in [0, 1), got {bf}")
            vals["bottom"] = bf
        if top is not None:
            tf = _check_finite(top, "top")
            if not (0.0 < tf <= 1.0):
                raise ValueError(f"top must be in (0, 1], got {tf}")
            vals["top"] = tf
        if wspace is not None:
            wf = _check_finite(wspace, "wspace")
            if wf < 0.0:
                raise ValueError(f"wspace must be non-negative, got {wf}")
            vals["wspace"] = wf
        if hspace is not None:
            hf = _check_finite(hspace, "hspace")
            if hf < 0.0:
                raise ValueError(f"hspace must be non-negative, got {hf}")
            vals["hspace"] = hf

        eff_left = vals.get("left", self._subplots_adjust_params.get("left"))
        eff_right = vals.get("right", self._subplots_adjust_params.get("right"))
        if eff_left is not None and eff_right is not None and eff_left >= eff_right:
            raise ValueError(f"left ({eff_left}) cannot be >= right ({eff_right})")
        eff_bottom = vals.get("bottom", self._subplots_adjust_params.get("bottom"))
        eff_top = vals.get("top", self._subplots_adjust_params.get("top"))
        if eff_bottom is not None and eff_top is not None and eff_bottom >= eff_top:
            raise ValueError(f"bottom ({eff_bottom}) cannot be >= top ({eff_top})")

        self._subplots_adjust_params.update(vals)
        self._apply_subplots_adjust()
        return cast("Figure", self)

    def get_size_inches(self) -> tuple[float, float]:
        """Return the current figure size ``(width, height)`` in inches.

        Returns
        -------
        tuple of (float, float)
            Solved ``(width_in, height_in)`` in inches.
        """
        try:
            layout = json.loads(self._handle.layout_json())
            fw_pt = float(layout.get("figure_width_pt", 0.0))
            fh_pt = float(layout.get("figure_height_pt", 0.0))
            if (
                math.isfinite(fw_pt)
                and fw_pt > 0.0
                and math.isfinite(fh_pt)
                and fh_pt > 0.0
            ):
                return (fw_pt / 72.0, fh_pt / 72.0)
        except (AttributeError, KeyError, RuntimeError, TypeError, ValueError) as exc:
            _LOGGER.debug("Failed to read figure size from layout_json: %s", exc)
        try:
            sz = json.loads(self._handle.spec_meta_json()).get("size_in")
            if isinstance(sz, (list, tuple)) and len(sz) == 2:
                return (float(sz[0]), float(sz[1]))
        except (
            AttributeError,
            IndexError,
            KeyError,
            RuntimeError,
            TypeError,
            ValueError,
        ) as exc:
            _LOGGER.debug("Failed to read figure size from spec_meta_json: %s", exc)
        return (6.4, 4.8)

    def _apply_subplots_adjust(self) -> None:
        """Recompute and push all stored Matplotlib ``subplots_adjust`` fractions to the layout solver."""
        params = self._subplots_adjust_params
        if not params:
            return
        layout_doc: dict[str, Any] = {}
        try:
            layout_doc = json.loads(self._handle.layout_json())
        except (AttributeError, KeyError, RuntimeError, TypeError, ValueError) as exc:
            _LOGGER.debug("Failed to read layout_json for figure dimensions: %s", exc)
            layout_doc = {}
        fw_pt = float(layout_doc.get("figure_width_pt", 0.0))
        fh_pt = float(layout_doc.get("figure_height_pt", 0.0))
        if not (
            math.isfinite(fw_pt)
            and fw_pt > 0.0
            and math.isfinite(fh_pt)
            and fh_pt > 0.0
        ):
            fig_w, fig_h = self.get_size_inches()
            fw_pt = float(fig_w) * 72.0
            fh_pt = float(fig_h) * 72.0

        eff_left = params.get("left")
        eff_right = params.get("right")
        eff_bottom = params.get("bottom")
        eff_top = params.get("top")

        l_pt = eff_left * fw_pt if eff_left is not None else None
        r_pt = (1.0 - eff_right) * fw_pt if eff_right is not None else None
        b_pt = eff_bottom * fh_pt if eff_bottom is not None else None
        t_pt = (1.0 - eff_top) * fh_pt if eff_top is not None else None

        # Apply explicit outer margins first when any spacing ratio depends on an omitted
        # opposite margin so `layout_json()` reports the exact actual solved edges at the
        # current figure size instead of substituting mismatched fixed fractions.
        if ("wspace" in params and (eff_left is None or eff_right is None)) or (
            "hspace" in params and (eff_bottom is None or eff_top is None)
        ):
            self._handle.set_grid_spacing(
                left_pad_pt=l_pt,
                right_pad_pt=r_pt,
                bottom_pad_pt=b_pt,
                top_pad_pt=t_pt,
            )
            try:
                layout_doc = json.loads(self._handle.layout_json())
                fw_pt = float(layout_doc.get("figure_width_pt") or fw_pt)
                fh_pt = float(layout_doc.get("figure_height_pt") or fh_pt)
            except (
                AttributeError,
                KeyError,
                RuntimeError,
                TypeError,
                ValueError,
            ) as exc:
                _LOGGER.debug(
                    "Failed to refresh figure dimensions from layout_json: %s", exc
                )

        ax_lays = layout_doc.get("axes") or []

        ws_pt: float | None = None
        if "wspace" in params:
            ncols = max(1, int(self._ncols))
            left_x_pt = l_pt if l_pt is not None else 0.125 * fw_pt
            right_x_pt = (fw_pt - r_pt) if r_pt is not None else 0.9 * fw_pt
            if (eff_left is None or eff_right is None) and ax_lays:
                xs0 = [
                    float(a["plot_box"]["x"])
                    for a in ax_lays
                    if isinstance(a.get("plot_box"), dict)
                ]
                xs1 = [
                    float(a["plot_box"]["x"]) + float(a["plot_box"]["width"])
                    for a in ax_lays
                    if isinstance(a.get("plot_box"), dict)
                ]
                if eff_left is None and xs0:
                    left_x_pt = min(xs0)
                if eff_right is None and xs1:
                    right_x_pt = max(xs1)
            avail_w_pt = max(1.0, right_x_pt - left_x_pt)
            avg_ax_w_pt = avail_w_pt / (ncols + max(0, ncols - 1) * params["wspace"])
            ws_pt = params["wspace"] * avg_ax_w_pt

        hs_pt: float | None = None
        if "hspace" in params:
            nrows = max(1, int(self._nrows))
            top_y_pt = t_pt if t_pt is not None else (1.0 - 0.88) * fh_pt
            bottom_y_pt = (fh_pt - b_pt) if b_pt is not None else (1.0 - 0.11) * fh_pt
            if (eff_bottom is None or eff_top is None) and ax_lays:
                ys0 = [
                    float(a["plot_box"]["y"])
                    for a in ax_lays
                    if isinstance(a.get("plot_box"), dict)
                ]
                ys1 = [
                    float(a["plot_box"]["y"]) + float(a["plot_box"]["height"])
                    for a in ax_lays
                    if isinstance(a.get("plot_box"), dict)
                ]
                if eff_top is None and ys0:
                    top_y_pt = min(ys0)
                if eff_bottom is None and ys1:
                    bottom_y_pt = max(ys1)
            avail_h_pt = max(1.0, bottom_y_pt - top_y_pt)
            avg_ax_h_pt = avail_h_pt / (nrows + max(0, nrows - 1) * params["hspace"])
            hs_pt = params["hspace"] * avg_ax_h_pt

        self._tight_effective = False
        self._layout_options["tight"] = False
        if ws_pt is not None:
            self._wspace_explicit = True
            self._wspace_derived = False
        if hs_pt is not None:
            self._hspace_explicit = True
            self._hspace_derived = False

        self._handle.set_grid_spacing(
            wspace_pt=ws_pt,
            hspace_pt=hs_pt,
            left_pad_pt=l_pt,
            right_pad_pt=r_pt,
            top_pad_pt=t_pt,
            bottom_pad_pt=b_pt,
        )

    @property
    def handle(self) -> FigureHandle:
        """Underlying native Rust ``FigureHandle`` (unwrapping any live viewer sync proxy)."""
        if isinstance(self._handle, _LiveSyncHandle):
            return self._handle._raw
        return self._handle

    @property
    def gridspec(self) -> Any:
        """Return a `GridSpec` representing this figure's grid geometry and spacing."""
        from .gridspec import GridSpec

        grid = json.loads(self._handle.spec_meta_json()).get("grid", {})
        wr = grid.get("width_ratios")
        hr = grid.get("height_ratios")
        w_ratios = wr if isinstance(wr, list) and len(wr) == self._ncols else None
        h_ratios = hr if isinstance(hr, list) and len(hr) == self._nrows else None
        return GridSpec(
            self._nrows,
            self._ncols,
            width_ratios=w_ratios,
            height_ratios=h_ratios,
            wspace=f"{grid['wspace_pt']}pt"
            if grid.get("wspace_pt") is not None
            else None,
            hspace=f"{grid['hspace_pt']}pt"
            if grid.get("hspace_pt") is not None
            else None,
            left=f"{grid['left_pad_pt']}pt"
            if grid.get("left_pad_pt") is not None
            else None,
            right=f"{grid['right_pad_pt']}pt"
            if grid.get("right_pad_pt") is not None
            else None,
            top=f"{grid['top_pad_pt']}pt"
            if grid.get("top_pad_pt") is not None
            else None,
            bottom=f"{grid['bottom_pad_pt']}pt"
            if grid.get("bottom_pad_pt") is not None
            else None,
        )

    def get_axis_sharing(self) -> tuple[int, int]:
        """Return ``(sharex, sharey)`` axis sharing levels (0 through 4).

        Returns
        -------
        tuple of (int, int)
            Current ``(sharex_level, sharey_level)`` pair in ``0..4``.
        """
        grid = json.loads(self._handle.spec_meta_json()).get("grid", {})
        mode_map = {"None": 0, "Auto": 3, "All": 3, "Row": 3, "Col": 3}
        sx_lvl = grid.get("share_x_level")
        sy_lvl = grid.get("share_y_level")
        sx = (
            int(sx_lvl)
            if sx_lvl is not None
            else mode_map.get(str(grid.get("share_x", "Auto")), 3)
        )
        sy = (
            int(sy_lvl)
            if sy_lvl is not None
            else mode_map.get(str(grid.get("share_y", "Auto")), 3)
        )
        return (sx, sy)

    def set_axis_sharing(
        self,
        level: bool | int | str,
        which: str = "both",
    ) -> Figure:
        """Set axis sharing level for ``'both'``, ``'x'``, or ``'y'`` channels.

        Parameters
        ----------
        level : bool, int, or str
            Sharing level from ``0`` (none) through ``4`` (all), boolean, or mode name
            (``"none"``, ``"auto"``, ``"all"``, ``"row"``, ``"col"``, ``"labels"``,
            ``"limits"``).
        which : {'both', 'x', 'y'}, default 'both'
            Axis channel(s) to update.

        Returns
        -------
        Figure
            ``self`` for method chaining.
        """
        w = str(which).strip().lower()
        if w not in ("both", "x", "y"):
            raise ValueError(f"which must be 'both', 'x', or 'y', got {which!r}")
        mode, lvl = _parse_share_arg(level)
        if lvl is None:
            lvl = 3
        self._handle.set_share_levels(
            lvl if w in ("both", "x") else None,
            lvl if w in ("both", "y") else None,
        )
        if mode is not None and str(mode).lower() in (
            "none",
            "auto",
            "all",
            "row",
            "col",
        ):
            self._handle.set_share_modes(
                share_x=str(mode).lower() if w in ("both", "x") else None,
                share_y=str(mode).lower() if w in ("both", "y") else None,
            )
        return cast("Figure", self)
