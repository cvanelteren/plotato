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


def _parse_scatter_edgecolors(
    eff_ec: ColorLike | ColorSequence | None,
) -> tuple[str | None, list[str | None] | None]:
    """Parse scalar or per-point ``edgecolor``/``edgecolors`` into ``(scalar_ec, per_point_ecs)``."""
    if eff_ec is None:
        return (None, None)
    if isinstance(eff_ec, str):
        s = eff_ec.strip()
        return (None if (not s or s.lower() in ("none", "transparent")) else s, None)
    if isinstance(eff_ec, (list, tuple, np.ndarray)):
        is_1d_rgba = (
            (not isinstance(eff_ec, np.ndarray) or eff_ec.ndim == 1)
            and len(eff_ec) in (3, 4)
            and all(isinstance(v, (int, float, np.number)) for v in eff_ec)
        )
        if is_1d_rgba:
            coerced = _coerce_single_color(eff_ec)
            if coerced is None or str(coerced).strip().lower() in (
                "none",
                "transparent",
            ):
                return (None, None)
            return (str(coerced), None)
        if (
            isinstance(eff_ec, np.ndarray)
            and eff_ec.ndim == 2
            and eff_ec.shape[1] in (3, 4)
        ):
            items: list[str | None] = []
            for row in eff_ec:
                if eff_ec.shape[1] == 4 and float(row[3]) <= 0.0:
                    items.append(None)
                else:
                    items.append(
                        rgba_to_hex(
                            tuple(float(v) for v in row),
                            include_alpha=(
                                eff_ec.shape[1] == 4 and float(row[3]) < 1.0
                            ),
                        )
                    )
        else:
            items = []
            for entry in eff_ec:
                coerced = _coerce_single_color(
                    cast("ColorLike | ColorSequence | None", entry)
                )
                if coerced is None or str(coerced).strip().lower() in (
                    "none",
                    "transparent",
                ):
                    items.append(None)
                else:
                    items.append(str(coerced))
        if not items:
            return (None, None)
        first_valid = next((c for c in items if c is not None), None)
        if len(items) == 1 or all(c == items[0] for c in items):
            return (items[0], None)
        return (first_valid, items)
    coerced = _coerce_single_color(eff_ec)
    if coerced is None or str(coerced).strip().lower() in ("none", "transparent"):
        return (None, None)
    return (str(coerced), None)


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
        per_point_edgecolors: list[str | None] | None = None,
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
        if hue is not None or by is not None:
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

        if (
            per_point_edgecolors is not None
            and hue_masks is not None
            and len(per_point_edgecolors) == hue_masks[0].size
        ):
            ec_slices: list[list[str | None] | None] = [
                [ec_i for ec_i, keep in zip(per_point_edgecolors, m) if keep]
                for m in hue_masks
            ]
        else:
            ec_slices = [per_point_edgecolors] * len(groups)

        last_color = resolved_color
        last_series_idx: int | None = None
        last_offsets: np.ndarray | None = None
        n_original_rows: int = int(hue_masks[0].size) if hue_masks is not None else 0
        full_offsets_acc: np.ndarray | None = (
            np.full((int(hue_masks[0].size), 2), np.nan, dtype=np.float64)
            if (hue_masks is not None and len(groups) > 1)
            else None
        )
        split_series_indices: list[int] = []
        split_masks: list[list[int]] = []
        for idx, ((hue_label, grp), grp_c, grp_eff_s, grp_ec_list) in enumerate(
            zip(groups, c_slices, s_slices, ec_slices)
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
            if hue_masks is not None and idx < len(hue_masks):
                grp_orig_rows = [int(r) for r in np.flatnonzero(hue_masks[idx])]
            else:
                grp_orig_rows = list(range(int(x_arr_f.size)))
                n_original_rows = int(x_arr_f.size)
            if (
                full_offsets_acc is not None
                and len(grp_orig_rows) == x_arr_f.size
                and x_arr_f.size > 0
            ):
                full_offsets_acc[grp_orig_rows, 0] = x_arr_f
                full_offsets_acc[grp_orig_rows, 1] = y_arr_f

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
                runs_rgb: list[tuple[tuple[str, float, str | None], list[int]]] = []
                for pi in range(x_arr_f.size):
                    row = grp_c[pi]
                    a_i = (
                        float(row[3]) * grp_alpha if grp_c.shape[1] == 4 else grp_alpha
                    )
                    hx = rgba_to_hex(
                        (float(row[0]), float(row[1]), float(row[2])),
                        include_alpha=False,
                    )
                    ec_i = (
                        grp_ec_list[pi]
                        if (
                            grp_ec_list is not None and len(grp_ec_list) == x_arr_f.size
                        )
                        else grp_ec
                    )
                    key_rgb = (hx, round(a_i, 4), ec_i)
                    if runs_rgb and runs_rgb[-1][0] == key_rgb:
                        runs_rgb[-1][1].append(pi)
                    else:
                        runs_rgb.append((key_rgb, [pi]))
                last_series_idx = self._current_series_count()
                last_offsets = (
                    np.column_stack([x_arr_f, y_arr_f])
                    if x_arr_f.size > 0
                    else np.empty((0, 2))
                )
                for k_i, ((hx, a_i, ec_i), pt_idxs) in enumerate(runs_rgb):
                    sub_s: object = s_vec[pt_idxs] if s_vec is not None else grp_s
                    if isinstance(sub_s, np.ndarray) and sub_s.size == 1:
                        sub_s = float(sub_s.ravel()[0])
                    split_series_indices.append(self._current_series_count())
                    split_masks.append([grp_orig_rows[p] for p in pt_idxs])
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
                        edgecolor=ec_i,
                        edgewidth=(
                            grp_ew
                            if grp_ew is not None
                            else (0.8 if ec_i is not None else None)
                        ),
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
                runs_col: list[tuple[tuple[str, str | None], list[int]]] = []
                for pi, c_str in enumerate(per_point_str_colors):
                    ec_i = (
                        grp_ec_list[pi]
                        if (
                            grp_ec_list is not None and len(grp_ec_list) == x_arr_f.size
                        )
                        else grp_ec
                    )
                    key_col = (c_str, ec_i)
                    if runs_col and runs_col[-1][0] == key_col:
                        runs_col[-1][1].append(pi)
                    else:
                        runs_col.append((key_col, [pi]))
                last_series_idx = self._current_series_count()
                last_offsets = (
                    np.column_stack([x_arr_f, y_arr_f])
                    if x_arr_f.size > 0
                    else np.empty((0, 2))
                )
                for k_i, ((c_str, ec_i), pt_idxs) in enumerate(runs_col):
                    sub_s_col: object = s_vec[pt_idxs] if s_vec is not None else grp_s
                    if isinstance(sub_s_col, np.ndarray) and sub_s_col.size == 1:
                        sub_s_col = float(sub_s_col.ravel()[0])
                    split_series_indices.append(self._current_series_count())
                    split_masks.append([grp_orig_rows[p] for p in pt_idxs])
                    self._handle.add_scatter(
                        self._id,
                        x_arr_f[pt_idxs],
                        y_arr_f[pt_idxs],
                        sizes=sub_s_col,
                        color=c_str,
                        c_values=None,
                        colormap=None,
                        vmin=None,
                        vmax=None,
                        marker=grp_mk,
                        edgecolor=ec_i,
                        edgewidth=(
                            grp_ew
                            if grp_ew is not None
                            else (0.8 if ec_i is not None else None)
                        ),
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
                emit_orig_rows = [grp_orig_rows[i] for i in scatter_source_indices]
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
                emit_orig_rows = grp_orig_rows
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
            if grp_ec_list is not None and len(grp_ec_list) == x_arr_f.size:
                ec_emit = (
                    [ec_i for ec_i, keep in zip(grp_ec_list, fin_xy) if keep]
                    if (x_arr_f.size > 0 and not np.all(fin_xy))
                    else grp_ec_list
                )
                s_vec_ec = (
                    np.asarray(s_emit, dtype=np.float64).ravel()
                    if (
                        s_emit is not None
                        and not np.isscalar(s_emit)
                        and np.asarray(s_emit).size == x_emit.size
                    )
                    else None
                )
                runs_ec: list[tuple[str | None, list[int]]] = []
                for pi, ec_i in enumerate(ec_emit):
                    if runs_ec and runs_ec[-1][0] == ec_i:
                        runs_ec[-1][1].append(pi)
                    else:
                        runs_ec.append((ec_i, [pi]))
                use_face_col = grp_color
                if use_face_col is None and c_emit is None:
                    use_face_col = self._handle.next_cycle_color(self._id)
                for k_i, (ec_i, pt_idxs) in enumerate(runs_ec):
                    sub_s_ec: object = (
                        s_vec_ec[pt_idxs] if s_vec_ec is not None else s_arg
                    )
                    if isinstance(sub_s_ec, np.ndarray) and sub_s_ec.size == 1:
                        sub_s_ec = float(sub_s_ec.ravel()[0])
                    sub_c_ec = (
                        c_emit[pt_idxs]
                        if (c_emit is not None and c_emit.size == x_emit.size)
                        else c_emit
                    )
                    split_series_indices.append(self._current_series_count())
                    split_masks.append([emit_orig_rows[p] for p in pt_idxs])
                    self._handle.add_scatter(
                        self._id,
                        x_emit[pt_idxs],
                        y_emit[pt_idxs],
                        sizes=sub_s_ec,
                        color=use_face_col,
                        c_values=sub_c_ec,
                        colormap=use_cmap,
                        vmin=use_vmin,
                        vmax=use_vmax,
                        marker=grp_mk,
                        edgecolor=ec_i,
                        edgewidth=(
                            eff_ew_f
                            if eff_ew_f is not None
                            else (0.8 if ec_i is not None else None)
                        ),
                        alpha=eff_alpha_f,
                        label=grp_label if k_i == 0 else None,
                        zorder=zorder,
                    )
                continue

            if len(groups) > 1 or scatter_source_indices is not None:
                split_series_indices.append(self._current_series_count())
                split_masks.append(list(emit_orig_rows))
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
        if split_series_indices:
            finite_orig_rows = sorted({r for m in split_masks for r in m})
            orig_to_finite = {r: i for i, r in enumerate(finite_orig_rows)}
            split_masks_finite: list[list[int]] | None = [
                [orig_to_finite[r] for r in m] for m in split_masks
            ]
            if full_offsets_acc is not None:
                handle_offsets: np.ndarray | None = (
                    full_offsets_acc[finite_orig_rows].copy()
                    if finite_orig_rows
                    else np.empty((0, 2), dtype=np.float64)
                )
            else:
                handle_offsets = last_offsets
        else:
            n_fin_plain = int(last_offsets.shape[0]) if last_offsets is not None else 0
            finite_orig_rows = list(range(n_fin_plain))
            split_masks_finite = None
            handle_offsets = last_offsets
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
            offsets=handle_offsets,
        )
        handle._n_original_rows = n_original_rows
        handle._finite_orig_rows = finite_orig_rows
        if split_series_indices:
            handle._series_indices = split_series_indices
            handle._split_masks = split_masks
            handle._split_masks_finite = split_masks_finite
        self.collections.append(handle)
        return handle


def _try_dispatch_scatter_3d(
    ax: _MixinBase,
    args: tuple[object, ...],
    *,
    x: object,
    y: object,
    s: object,
    c: object,
    size: object,
    sizes: object,
    ms: object,
    markersize: object,
    color: ColorLike | ColorSequence | None,
    fc: ColorLike | ColorSequence | None,
    facecolor: ColorLike | ColorSequence | None,
    facecolors: ColorLike | ColorSequence | None,
    cmap: object,
    colormap: object,
    vmin: float | None,
    vmax: float | None,
    alpha: object,
    label: object,
    labels: object,
    marker: object,
    colorbar: object,
    colorbar_kw: object,
    legend: object,
    legend_kw: object,
    extra_kwargs: dict[str, object],
) -> Mappable | _ArtistHandle | None:
    """Dispatch 3D ``ax.scatter(x, y, z, ...)`` calls to ``scatter3d``."""
    xs_kw = extra_kwargs.pop("xs", None)
    ys_kw = extra_kwargs.pop("ys", None)
    zs_kw = extra_kwargs.pop("zs", extra_kwargs.pop("z", None))
    x3: object = None
    y3: object = None
    z3: object = None
    s3: object = s
    c3: object = c
    if xs_kw is not None or ys_kw is not None or zs_kw is not None:
        x3 = (
            xs_kw
            if xs_kw is not None
            else (x if x is not None else (args[0] if len(args) >= 1 else None))
        )
        y3 = (
            ys_kw
            if ys_kw is not None
            else (y if y is not None else (args[1] if len(args) >= 2 else None))
        )
        z3 = zs_kw if zs_kw is not None else (args[2] if len(args) >= 3 else 0.0)
    elif len(args) >= 3:
        x3, y3, z3 = args[0], args[1], args[2]
        if len(args) >= 4 and s3 is None and not isinstance(args[3], str):
            s3 = args[3]
        if len(args) >= 5 and c3 is None:
            c3 = args[4]
    if x3 is None or y3 is None or z3 is None:
        return None
    x3_arr = np.asarray(x3, dtype=np.float64).ravel()
    y3_arr = np.asarray(y3, dtype=np.float64).ravel()
    if isinstance(z3, (int, float, np.number)):
        z3_arr = np.full(x3_arr.size, float(z3), dtype=np.float64)
    else:
        z3_arr = np.asarray(z3, dtype=np.float64).ravel()
    eff_s3 = s3 if s3 is not None else (size if size is not None else sizes)
    if eff_s3 is None:
        ms_raw = ms if ms is not None else markersize
        if ms_raw is not None:
            eff_s3 = (
                float(ms_raw) ** 2
                if isinstance(ms_raw, (int, float, np.number))
                else np.asarray(ms_raw, dtype=np.float64) ** 2
            )
    raw_fc3 = (
        color
        if color is not None
        else (
            fc
            if fc is not None
            else (facecolor if facecolor is not None else facecolors)
        )
    )
    eff_col3 = _coerce_single_color(raw_fc3) if raw_fc3 is not None else None
    eff_alpha3 = (
        float(alpha)
        if isinstance(alpha, (int, float, np.number))
        else float(np.nanmean(np.asarray(alpha, dtype=np.float64)))
    )
    eff_lbl3 = labels if labels is not None else label
    lbl3_str = (
        eff_lbl3 if (eff_lbl3 is None or isinstance(eff_lbl3, str)) else str(eff_lbl3)
    )
    res3 = ax.scatter3d(
        x3_arr,
        y3_arr,
        z3_arr,
        s=eff_s3,
        c=c3,
        color=eff_col3,
        cmap=str(cmap) if isinstance(cmap, str) else None,
        colormap=str(colormap) if isinstance(colormap, str) else None,
        vmin=vmin,
        vmax=vmax,
        alpha=eff_alpha3,
        label=lbl3_str,
        marker=str(marker) if marker is not None else None,
    )
    m_guide = res3 if isinstance(res3, Mappable) else None
    ax._maybe_add_guides(
        m_guide,
        colorbar=colorbar,
        colorbar_kw=colorbar_kw,
        legend=legend,
        legend_kw=legend_kw,
    )
    if isinstance(res3, Mappable):
        return res3
    return _ArtistHandle(
        ax,
        kind="marker",
        label=lbl3_str,
        color=eff_col3,
        sizes=cast("SizeLike | None", eff_s3),
        alpha=eff_alpha3,
    )
