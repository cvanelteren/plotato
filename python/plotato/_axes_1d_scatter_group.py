"""Grouped hue/by scatter emission helper for Plotato Axes."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, TYPE_CHECKING, cast
import numpy as np
from ._axes_helpers import (
    Mappable,
    _ArtistHandle,
    _coerce_single_color,
    _to_float_array,
)
from .colors import rgba_to_hex
from .data import (
    extract_1d_values,
    extract_grouped_hue,
    to_numeric_or_categorical,
)

if TYPE_CHECKING:
    from ._typing import ColorLike, ColorSequence, SizeLike


if TYPE_CHECKING:
    from ._typing_protocols import _AxesMixinHost as _MixinBase
else:
    _MixinBase = object


class _Axes1DScatterGroupMixin(_MixinBase):
    """Grouped hue/by scatter emission helper for Plotato Axes."""

    def _scatter_emit_grouped(
        self,
        *,
        data: object,
        x: object,
        y: object,
        hue: object,
        by: object,
        c_values: Any,
        eff_s: Any,
        per_point_str_colors: list[str] | None,
        resolved_color: ColorLike | ColorSequence | None,
        resolved_ec: str | None,
        resolved_ew: float | None,
        eff_alpha: float,
        eff_label: object,
        marker: str | None,
        inbounds: bool | None,
        raw_cmap: object,
        cmap_kw: dict[str, Any] | None,
        norm: object,
        vmin: float | None,
        vmax: float | None,
        zorder: int | None,
        sc_cycle_prop: Any,
        scatter_mappable: Callable[[object], Mappable],
        colorbar: object,
        colorbar_kw: dict[str, object] | None,
        legend: object,
        legend_kw: dict[str, object] | None,
    ) -> Mappable | _ArtistHandle:
        """Emit 1D / grouped hue scatter points with RGB(A), string-color, inbounds, and NaN support."""
        groups = extract_grouped_hue(data=data, x=x, y=y, hue=hue, by=by)
        mappable: Mappable | None = None

        hue_masks: list[np.ndarray] | None = None
        if (hue is not None or by is not None) and (
            c_values is not None or (eff_s is not None and not np.isscalar(eff_s))
        ):
            hue_key = hue if hue is not None else by
            hue_arr = extract_1d_values(data=data, key_or_values=hue_key)
            hue_list = hue_arr.tolist()
            hue_levels = list(dict.fromkeys(hue_list))
            cand_masks = [
                np.array([v == lvl for v in hue_list], dtype=bool) for lvl in hue_levels
            ]
            if len(cand_masks) == len(groups):
                hue_masks = cand_masks

        if c_values is not None and hue_masks is not None:
            c_slices = [c_values[m] for m in hue_masks]
        else:
            c_slices = [c_values] * len(groups)

        if eff_s is not None and not np.isscalar(eff_s) and hue_masks is not None:
            s_full = _to_float_array(eff_s).ravel()
            if s_full.size == hue_masks[0].size:
                s_slices = [s_full[m] for m in hue_masks]
            else:
                s_slices = [eff_s] * len(groups)
        else:
            s_slices = [eff_s] * len(groups)

        last_color = resolved_color
        last_series_idx: int | None = None
        last_offsets: np.ndarray | None = None
        for idx, ((hue_label, grp), grp_c, grp_eff_s) in enumerate(
            zip(groups, c_slices, s_slices)
        ):
            gx = grp["x"]
            gy = grp["y"]
            if gx is None or gy is None:
                raise ValueError("scatter() requires both x and y data")
            x_num, x_cats, x_dt = to_numeric_or_categorical(gx)
            y_num, y_cats, y_dt = to_numeric_or_categorical(gy)
            self._apply_auto_axis_types(x_cats, y_cats, x_dt, y_dt)
            if gx is not None:
                self._apply_temporal_x_ticks(gx, x_num, x_dt)

            x_arr_f = _to_float_array(x_num).ravel()
            y_arr_f = _to_float_array(y_num).ravel()

            grp_label = (
                str(hue_label)
                if hue_label is not None
                else (
                    eff_label
                    if isinstance(eff_label, str) or eff_label is None
                    else str(eff_label)
                )
            )
            grp_color = (
                resolved_color
                if isinstance(resolved_color, str)
                else sc_cycle_prop(idx, "color")
            )
            grp_mk = marker if marker is not None else sc_cycle_prop(idx, "marker")
            cyc_ec = sc_cycle_prop(
                idx, "edgecolors", "edgecolor", "ec", "markeredgecolor"
            )
            grp_ec = (
                resolved_ec
                if resolved_ec is not None
                else (str(_coerce_single_color(cyc_ec)) if cyc_ec is not None else None)
            )
            grp_ew = (
                resolved_ew
                if resolved_ew is not None
                else sc_cycle_prop(idx, "linewidths", "linewidth", "lw")
            )
            if grp_ec is not None and grp_ew is None:
                grp_ew = 0.8
            cyc_s = sc_cycle_prop(idx, "sizes", "s", "size", "markersize", "ms")
            grp_s = (
                float(cyc_s) if (grp_eff_s is None and cyc_s is not None) else grp_eff_s
            )
            cyc_a = sc_cycle_prop(idx, "alpha")
            grp_alpha = float(cyc_a) if cyc_a is not None else eff_alpha
            last_color = grp_color

            # Handle 2D (N, 3|4) RGB/RGBA color array passed via c=
            eff_grp_c = grp_c
            if (
                grp_c is not None
                and grp_c.ndim == 2
                and grp_c.shape[0] == x_arr_f.size
                and grp_c.shape[1] in (3, 4)
            ):
                eff_grp_c = None
                import warnings as _warnings

                _warnings.warn(
                    "scatter() received RGB(A) color array for c=; ignoring cmap.",
                    UserWarning,
                    stacklevel=3,
                )
                s_vec = (
                    np.broadcast_to(_to_float_array(grp_s).ravel(), (x_arr_f.size,))
                    if grp_s is not None and np.asarray(grp_s).size == x_arr_f.size
                    else None
                )
                by_hex: dict[tuple[str, float], list[int]] = {}
                for pi in range(x_arr_f.size):
                    row = grp_c[pi]
                    a_i = (
                        float(row[3]) * grp_alpha if grp_c.shape[1] == 4 else grp_alpha
                    )
                    hx = rgba_to_hex(
                        (float(row[0]), float(row[1]), float(row[2])),
                        include_alpha=False,
                    )
                    by_hex.setdefault((hx, round(a_i, 4)), []).append(pi)
                last_series_idx = self._current_series_count()
                last_offsets = (
                    np.column_stack([x_arr_f, y_arr_f])
                    if x_arr_f.size > 0
                    else np.empty((0, 2))
                )
                for k_i, ((hx, a_i), pt_idxs) in enumerate(by_hex.items()):
                    sub_s = s_vec[pt_idxs] if s_vec is not None else grp_s
                    self._handle.add_scatter(
                        self._id,
                        x_arr_f[pt_idxs],
                        y_arr_f[pt_idxs],
                        sizes=sub_s,
                        color=hx,
                        c_values=None,
                        colormap=None,
                        vmin=None,
                        vmax=None,
                        marker=grp_mk,
                        edgecolor=grp_ec,
                        edgewidth=grp_ew,
                        alpha=float(a_i),
                        label=grp_label if k_i == 0 else None,
                        zorder=zorder,
                    )
                continue

            # Handle per-point string color list (e.g. c=["red", "blue", ...])
            if (
                per_point_str_colors is not None
                and len(per_point_str_colors) == x_arr_f.size
                and eff_grp_c is None
            ):
                s_vec = (
                    np.broadcast_to(_to_float_array(grp_s).ravel(), (x_arr_f.size,))
                    if grp_s is not None and np.asarray(grp_s).size == x_arr_f.size
                    else None
                )
                by_col: dict[str, list[int]] = {}
                for pi, c_str in enumerate(per_point_str_colors):
                    by_col.setdefault(c_str, []).append(pi)
                last_series_idx = self._current_series_count()
                last_offsets = (
                    np.column_stack([x_arr_f, y_arr_f])
                    if x_arr_f.size > 0
                    else np.empty((0, 2))
                )
                for k_i, (c_str, pt_idxs) in enumerate(by_col.items()):
                    sub_s = s_vec[pt_idxs] if s_vec is not None else grp_s
                    self._handle.add_scatter(
                        self._id,
                        x_arr_f[pt_idxs],
                        y_arr_f[pt_idxs],
                        sizes=sub_s,
                        color=c_str,
                        c_values=None,
                        colormap=None,
                        vmin=None,
                        vmax=None,
                        marker=grp_mk,
                        edgecolor=grp_ec,
                        edgewidth=grp_ew,
                        alpha=grp_alpha,
                        label=grp_label if k_i == 0 else None,
                        zorder=zorder,
                    )
                continue

            # inbounds=True: compute auto vmin/vmax (and unset axis limits) only from in-bounds points
            eff_inbounds = bool(inbounds) if inbounds is not None else False
            c_for_style = eff_grp_c
            if eff_inbounds and (self._user_xlim or self._user_ylim):
                ib_mask = np.isfinite(x_arr_f) & np.isfinite(y_arr_f)
                if self._user_xlim:
                    xlo, xhi = self.get_xlim()
                    lo_x, hi_x = min(xlo, xhi), max(xlo, xhi)
                    ib_mask &= (x_arr_f >= lo_x) & (x_arr_f <= hi_x)
                if self._user_ylim:
                    ylo, yhi = self.get_ylim()
                    lo_y, hi_y = min(ylo, yhi), max(ylo, yhi)
                    ib_mask &= (y_arr_f >= lo_y) & (y_arr_f <= hi_y)
                if np.any(ib_mask):
                    if eff_grp_c is not None and eff_grp_c.size == ib_mask.size:
                        c_for_style = eff_grp_c[ib_mask]
                    if self._user_xlim and not self._user_ylim:
                        sub_y = y_arr_f[ib_mask]
                        ymin_ib, ymax_ib = float(np.min(sub_y)), float(np.max(sub_y))
                        pad_y = 0.05 * max(1e-12, ymax_ib - ymin_ib)
                        self._handle.format_axes(
                            self._id, ylim=(ymin_ib - pad_y, ymax_ib + pad_y)
                        )
                    elif self._user_ylim and not self._user_xlim:
                        sub_x = x_arr_f[ib_mask]
                        xmin_ib, xmax_ib = float(np.min(sub_x)), float(np.max(sub_x))
                        pad_x = 0.05 * max(1e-12, xmax_ib - xmin_ib)
                        self._handle.format_axes(
                            self._id, xlim=(xmin_ib - pad_x, xmax_ib + pad_x)
                        )

            if eff_grp_c is not None:
                mappable = scatter_mappable(c_for_style)
                use_cmap: str | None = (
                    mappable.colormap if mappable is not None else None
                )
                use_vmin: float | None = mappable.vmin if mappable is not None else None
                use_vmax: float | None = mappable.vmax if mappable is not None else None
            else:
                use_cmap = (
                    self._register_cmap(raw_cmap, cmap_kw=cmap_kw)
                    if (raw_cmap is not None or cmap_kw)
                    else None
                )
                use_vmin, use_vmax = self._apply_norm_and_bounds(norm, vmin, vmax)

            fin_xy = np.isfinite(x_arr_f) & np.isfinite(y_arr_f)
            scatter_source_len: int | None = None
            scatter_source_indices: list[int] | None = None
            if x_arr_f.size > 0 and not np.all(fin_xy):
                scatter_source_len = int(x_arr_f.size)
                scatter_source_indices = [int(i) for i in np.flatnonzero(fin_xy)]
                x_emit = x_arr_f[fin_xy]
                y_emit = y_arr_f[fin_xy]
                c_emit = (
                    eff_grp_c[fin_xy]
                    if (eff_grp_c is not None and eff_grp_c.size == fin_xy.size)
                    else eff_grp_c
                )
                s_emit = (
                    np.asarray(grp_s, dtype=np.float64).ravel()[fin_xy]
                    if (grp_s is not None and np.asarray(grp_s).size == fin_xy.size)
                    else grp_s
                )
            else:
                x_emit, y_emit, c_emit, s_emit = x_arr_f, y_arr_f, eff_grp_c, grp_s

            last_series_idx = self._current_series_count()
            last_offsets = (
                np.column_stack([x_emit, y_emit])
                if x_emit.size > 0
                else np.empty((0, 2))
            )
            eff_ew_f = None if grp_ew is None else float(np.asarray(grp_ew).ravel()[0])
            eff_alpha_f = (
                float(np.asarray(grp_alpha).ravel()[0])
                if grp_alpha is not None
                else 1.0
            )
            s_arg = (
                float(np.asarray(s_emit, dtype=np.float64).ravel()[0])
                if (isinstance(s_emit, np.ndarray) and s_emit.size == 1)
                else s_emit
            )
            self._handle.add_scatter(
                self._id,
                x_emit,
                y_emit,
                sizes=s_arg,
                color=grp_color,
                c_values=c_emit,
                colormap=use_cmap,
                vmin=use_vmin,
                vmax=use_vmax,
                marker=grp_mk,
                edgecolor=grp_ec,
                edgewidth=eff_ew_f,
                alpha=eff_alpha_f,
                label=grp_label,
                zorder=zorder,
                source_len=scatter_source_len,
                source_indices=scatter_source_indices,
            )

        self._maybe_add_guides(
            mappable,
            colorbar=colorbar,
            colorbar_kw=colorbar_kw,
            legend=legend,
            legend_kw=legend_kw,
        )
        if mappable is not None:
            return mappable
        handle = _ArtistHandle(
            self,
            kind="marker",
            label=eff_label
            if isinstance(eff_label, str) or eff_label is None
            else str(eff_label),
            color=last_color,
            edgecolor=resolved_ec,
            sizes=cast("SizeLike | None", eff_s),
            alpha=eff_alpha,
            series_idx=last_series_idx,
            offsets=last_offsets,
        )
        self.collections.append(handle)
        return handle
