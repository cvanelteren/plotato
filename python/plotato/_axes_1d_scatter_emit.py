"""WCS/transformed and 2D array scatter emission helpers for Plotato Axes."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any
import numpy as np
from ._axes_helpers import (
    Mappable,
    _ArtistHandle,
    _coerce_single_color,
)
from .data import (
    to_numeric_or_categorical,
)
from .wcs import _is_skycoord, _is_wcs_transform, transform_xy_for_wcs

if TYPE_CHECKING:
    from ._typing import ArrayLike, ColorLike, ColorSequence, TransformLike
    from ._typing_protocols import _AxesMixinHost as _MixinBase
else:
    _MixinBase = object


class _Axes1DScatterEmitMixin(_MixinBase):
    """WCS/transformed and 2D array scatter emission helpers for Plotato Axes."""

    def _scatter_emit_wcs_or_transformed(
        self,
        *,
        x: ArrayLike,
        y: ArrayLike | None,
        transform: TransformLike | None,
        c_values: Any,
        scatter_mappable: Callable[[object], Mappable],
        raw_cmap: object,
        cmap_kw: dict[str, Any] | None,
        norm: object,
        vmin: float | None,
        vmax: float | None,
        resolved_color: ColorLike | ColorSequence | None,
        call_colors: list[str] | None,
        eff_s: Any,
        marker: str | None,
        resolved_ec: str | None,
        resolved_ew: float | None,
        eff_alpha: float,
        eff_label: object,
        zorder: int | None,
        colorbar: object,
        colorbar_kw: dict[str, object] | None,
        legend: object,
        legend_kw: dict[str, object] | None,
    ) -> Mappable | _ArtistHandle | None:
        """Emit WCS/SkyCoord or non-data transformed scatter series when applicable."""
        if _is_wcs_transform(transform) or _is_skycoord(x):
            tx = transform if transform is not None else (self._wcs_frame or "world")
            gx_pix, gy_pix = transform_xy_for_wcs(self, x, y, tx)
            mappable: Mappable | None = None
            if c_values is not None:
                mappable = scatter_mappable(c_values)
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
            use_col = (
                resolved_color
                if isinstance(resolved_color, str)
                else (
                    call_colors[0]
                    if call_colors
                    else self._handle.next_cycle_color(self._id)
                )
            )
            lbl_str = (
                eff_label
                if isinstance(eff_label, str) or eff_label is None
                else str(eff_label)
            )
            self._handle.add_scatter(
                self._id,
                gx_pix,
                gy_pix,
                sizes=eff_s,
                color=use_col,
                c_values=c_values,
                colormap=use_cmap,
                vmin=use_vmin,
                vmax=use_vmax,
                marker=marker,
                edgecolor=resolved_ec,
                edgewidth=resolved_ew,
                alpha=eff_alpha,
                label=lbl_str,
                zorder=zorder,
            )
            self._maybe_add_guides(
                mappable,
                colorbar=colorbar,
                colorbar_kw=colorbar_kw,
                legend=legend,
                legend_kw=legend_kw,
            )
            return (
                mappable
                if mappable is not None
                else _ArtistHandle(
                    self,
                    kind="marker",
                    label=lbl_str,
                    color=use_col,
                    edgecolor=resolved_ec,
                    sizes=eff_s,
                    alpha=eff_alpha,
                )
            )

        if transform is not None:
            from .patches import (
                _needs_point_transform,
                _next_series_idx,
                _register_transformed_patch_record,
                _transform_points,
            )

            if _needs_point_transform(self, transform):
                x_raw_arr = np.asarray(x, dtype=np.float64).ravel()
                y_raw_arr = (
                    np.asarray(y, dtype=np.float64).ravel()
                    if y is not None
                    else np.arange(x_raw_arr.size, dtype=np.float64)
                )
                n_pt = min(x_raw_arr.size, y_raw_arr.size)
                raw_pts = [
                    (float(x_raw_arr[i]), float(y_raw_arr[i])) for i in range(n_pt)
                ]
                # Validate transform ownership immediately (e.g., cross-figure checks)
                _transform_points(self, raw_pts, transform)
                mappable_tf: Mappable | None = None
                if c_values is not None:
                    mappable_tf = scatter_mappable(c_values)
                    use_cmap_tf: str | None = (
                        mappable_tf.colormap if mappable_tf is not None else None
                    )
                    use_vmin_tf: float | None = (
                        mappable_tf.vmin if mappable_tf is not None else None
                    )
                    use_vmax_tf: float | None = (
                        mappable_tf.vmax if mappable_tf is not None else None
                    )
                else:
                    use_cmap_tf = (
                        self._register_cmap(raw_cmap, cmap_kw=cmap_kw)
                        if (raw_cmap is not None or cmap_kw)
                        else None
                    )
                    use_vmin_tf, use_vmax_tf = self._apply_norm_and_bounds(
                        norm, vmin, vmax
                    )
                use_col_tf = (
                    resolved_color
                    if isinstance(resolved_color, str)
                    else (
                        call_colors[0]
                        if call_colors
                        else self._handle.next_cycle_color(self._id)
                    )
                )
                lbl_str_tf = (
                    eff_label
                    if isinstance(eff_label, str) or eff_label is None
                    else str(eff_label)
                )
                scatter_idx = _next_series_idx(self)
                nan_arr = np.full(n_pt, np.nan, dtype=np.float64)
                self._handle.add_scatter(
                    self._id,
                    nan_arr,
                    nan_arr,
                    sizes=eff_s,
                    color=use_col_tf,
                    c_values=c_values,
                    colormap=use_cmap_tf,
                    vmin=use_vmin_tf,
                    vmax=use_vmax_tf,
                    marker=marker,
                    edgecolor=resolved_ec,
                    edgewidth=resolved_ew,
                    alpha=eff_alpha,
                    label=lbl_str_tf,
                    zorder=zorder,
                )
                if scatter_idx is not None:
                    _register_transformed_patch_record(
                        self,
                        {
                            "owner_handle": self._handle,
                            "layout_key": None,
                            "raw_pts": raw_pts,
                            "transform": transform,
                            "patch_idx": None,
                            "line_idx": None,
                            "scatter_idx": scatter_idx,
                            "closed_line": False,
                        },
                    )
                self._maybe_add_guides(
                    mappable_tf,
                    colorbar=colorbar,
                    colorbar_kw=colorbar_kw,
                    legend=legend,
                    legend_kw=legend_kw,
                )
                return (
                    mappable_tf
                    if mappable_tf is not None
                    else _ArtistHandle(
                        self,
                        kind="marker",
                        label=lbl_str_tf,
                        color=use_col_tf,
                        edgecolor=resolved_ec,
                        sizes=eff_s,
                        alpha=eff_alpha,
                    )
                )
        return None

    def _scatter_emit_2d_y(
        self,
        *,
        x: object,
        y_2d: np.ndarray,
        auto_x_from_1arg: bool,
        has_stat_reduction: bool,
        eff_means: bool,
        eff_medians: bool,
        eff_barstds: object,
        eff_boxstds: object,
        eff_shadestds: object,
        eff_fadestds: object,
        eff_barpctiles: object,
        eff_boxpctiles: object,
        eff_shadepctiles: object,
        eff_fadepctiles: object,
        eff_s: Any,
        c_values: Any,
        scatter_mappable: Callable[[object], Mappable],
        sc_cycle_prop: Any,
        resolved_color: ColorLike | ColorSequence | None,
        call_colors: list[str] | None,
        raw_cmap: object,
        cmap_kw: dict[str, Any] | None,
        norm: object,
        vmin: float | None,
        vmax: float | None,
        marker: str | None,
        resolved_ec: str | None,
        resolved_ew: float | None,
        eff_alpha: float,
        eff_label: object,
        zorder: int | None,
        colorbar: object,
        colorbar_kw: dict[str, object] | None,
        legend: object,
        legend_kw: dict[str, object] | None,
    ) -> Mappable | _ArtistHandle:
        """Emit 2D ``y`` scatter via statistical reduction or column iteration."""
        x_probe = np.asarray(x) if x is not None else None
        if has_stat_reduction:
            if auto_x_from_1arg:
                x_num = np.arange(y_2d.shape[1], dtype=np.float64)
                x_cats, x_dt = None, False
            elif x_probe is None or x_probe.ndim != 1 or x_probe.size != y_2d.shape[1]:
                x_num = np.arange(y_2d.shape[0], dtype=np.float64)
                x_cats, x_dt = None, False
            else:
                x_num, x_cats, x_dt = to_numeric_or_categorical(x)
            self._apply_auto_axis_types(x_cats, None, x_dt, False)
            if x is not None and (x_probe is None or x_probe.ndim != 2):
                self._apply_temporal_x_ticks(x, x_num, x_dt)
            use_col = (
                resolved_color
                if isinstance(resolved_color, str)
                else (
                    call_colors[0]
                    if call_colors
                    else self._handle.next_cycle_color(self._id)
                )
            )
            center = self._draw_2d_stat_reduction(
                x_num,
                y_2d,
                means=eff_means,
                medians=eff_medians,
                barstds=eff_barstds,
                boxstds=eff_boxstds,
                shadestds=eff_shadestds,
                fadestds=eff_fadestds,
                barpctiles=eff_barpctiles,
                boxpctiles=eff_boxpctiles,
                shadepctiles=eff_shadepctiles,
                fadepctiles=eff_fadepctiles,
                color=use_col,
                alpha=eff_alpha,
                zorder=zorder,
            )
            lbl_str = (
                eff_label
                if isinstance(eff_label, str) or eff_label is None
                else str(eff_label)
            )
            self._handle.add_scatter(
                self._id,
                x_num,
                center,
                sizes=eff_s,
                color=use_col,
                c_values=None,
                colormap=None,
                vmin=None,
                vmax=None,
                marker=marker,
                edgecolor=resolved_ec,
                edgewidth=resolved_ew,
                alpha=eff_alpha,
                label=lbl_str,
                zorder=zorder,
            )
            self._maybe_add_guides(
                None,
                colorbar=colorbar,
                colorbar_kw=colorbar_kw,
                legend=legend,
                legend_kw=legend_kw,
            )
            return _ArtistHandle(
                self,
                kind="marker",
                label=lbl_str,
                color=use_col,
                edgecolor=resolved_ec,
                sizes=eff_s,
                alpha=eff_alpha,
            )

        x_2d = (
            np.asarray(x_probe, dtype=np.float64)
            if (x_probe is not None and x_probe.ndim == 2)
            else None
        )
        x_1d = (
            np.arange(y_2d.shape[0], dtype=np.float64)
            if (x_probe is None or x_2d is not None)
            else np.asarray(x_probe, dtype=np.float64).ravel()
        )
        ncols = min(x_2d.shape[1], y_2d.shape[1]) if x_2d is not None else y_2d.shape[1]
        s_2d = (
            np.asarray(eff_s, dtype=np.float64)
            if (eff_s is not None and np.asarray(eff_s).ndim == 2)
            else None
        )
        c_2d = (
            c_values
            if (
                c_values is not None
                and c_values.ndim == 2
                and c_values.shape == y_2d.shape
            )
            else None
        )
        mappable: Mappable | None = None
        for col_idx in range(ncols):
            cx = x_2d[:, col_idx] if x_2d is not None else x_1d
            cy = y_2d[:, col_idx]
            cyc_s = sc_cycle_prop(col_idx, "sizes", "s", "size", "markersize", "ms")
            cs = (
                s_2d[:, col_idx]
                if s_2d is not None
                else (float(cyc_s) if (eff_s is None and cyc_s is not None) else eff_s)
            )
            cc = c_2d[:, col_idx] if c_2d is not None else None
            col_color = (
                resolved_color
                if isinstance(resolved_color, str)
                else sc_cycle_prop(col_idx, "color")
            )
            col_mk = marker if marker is not None else sc_cycle_prop(col_idx, "marker")
            cyc_ec = sc_cycle_prop(
                col_idx, "edgecolors", "edgecolor", "ec", "markeredgecolor"
            )
            col_ec = (
                resolved_ec
                if resolved_ec is not None
                else (str(_coerce_single_color(cyc_ec)) if cyc_ec is not None else None)
            )
            col_ew = (
                resolved_ew
                if resolved_ew is not None
                else sc_cycle_prop(col_idx, "linewidths", "linewidth", "lw")
            )
            if col_ec is not None and col_ew is None:
                col_ew = 0.8
            cyc_a = sc_cycle_prop(col_idx, "alpha")
            col_alpha = float(cyc_a) if cyc_a is not None else eff_alpha
            if cc is not None:
                mappable = scatter_mappable(cc)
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
            self._handle.add_scatter(
                self._id,
                cx,
                cy,
                sizes=cs,
                color=col_color,
                c_values=cc,
                colormap=use_cmap,
                vmin=use_vmin,
                vmax=use_vmax,
                marker=col_mk,
                edgecolor=col_ec,
                edgewidth=col_ew,
                alpha=col_alpha,
                label=eff_label
                if (col_idx == 0 and isinstance(eff_label, str))
                else None,
                zorder=zorder,
            )
        self._maybe_add_guides(
            mappable,
            colorbar=colorbar,
            colorbar_kw=colorbar_kw,
            legend=legend,
            legend_kw=legend_kw,
        )
        return (
            mappable
            if mappable is not None
            else _ArtistHandle(
                self,
                kind="marker",
                color=resolved_color,
                edgecolor=resolved_ec,
                sizes=eff_s,
                alpha=eff_alpha,
            )
        )
