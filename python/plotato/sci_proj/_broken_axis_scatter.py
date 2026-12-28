"""Scatter plotting across broken-axis segments for :class:`BrokenAxes`."""

from __future__ import annotations

from typing import Any, cast
from .._typing import (
    AlphaLike,
    ColorLike,
    ColorSequence,
    ColormapLike,
    DataContainer,
    DataKeyOrArray,
    GuidePlacement,
    LabelLike,
    SizeLike,
)

import numpy as np

from .._bridge import axes_bridge
from .._axes_helpers import _ArtistHandle, _coerce_single_color, _to_float_array
from ..axes import Mappable
from ..data import (
    extract_1d_values,
    extract_grouped_hue,
)
from ..rc import rc
from ._broken_axis_bands import _BrokenAxesBandsMixin
from ._broken_axis_grid import _is_tabular_data_obj, _resolve_scatter_sizes
from ._broken_axis_segments import _CMAP_OPT_KEYS, _hue_group_masks, _pop_alias
from ._common import first_not_none


class _BrokenAxesScatterMixin(_BrokenAxesBandsMixin):
    """Mixin providing :meth:`scatter` on :class:`BrokenAxes`."""

    def scatter(
        self,
        *args: Any,
        x: DataKeyOrArray | None = None,
        y: DataKeyOrArray | None = None,
        s: SizeLike | None = None,
        c: ColorLike | ColorSequence | None = None,
        data: DataContainer | None = None,
        hue: DataKeyOrArray | None = None,
        by: DataKeyOrArray | None = None,
        color: ColorLike | ColorSequence | None = None,
        cmap: ColormapLike | None = None,
        vmin: float | None = None,
        vmax: float | None = None,
        marker: str | None = None,
        alpha: AlphaLike = 1.0,
        label: LabelLike | None = None,
        zorder: int | None = None,
        colorbar: GuidePlacement | None = None,
        colorbar_kw: dict[str, Any] | None = None,
        legend: GuidePlacement | None = None,
        legend_kw: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> Mappable | _ArtistHandle:
        """Draw a 2D scatter plot filtered cleanly across broken segments.

        Filters points into each matching broken-axis panel while preserving a
        single shared colormap normalization ``[vmin, vmax]`` and marker-size
        scale across all segments.

        Parameters
        ----------
        *args : Any
            Up to 4 positional arguments ``(x, y[, s[, c]])``, or a single
            tabular DataFrame/mapping when ``data`` is omitted.
        x : array-like, str, or None, optional
            1D x-axis coordinates (or column name in ``data``).
        y : array-like, str, or None, optional
            1D y-axis coordinates matching ``x`` (or column name in ``data``).
        s : float, array-like, str, or None, optional
            Scalar marker area or per-point marker areas in points^2 (or column
            name in ``data``).
        c : str, sequence, array-like, or None, optional
            Single color, per-point color sequence, or 1D scalar numeric array
            (or column name in ``data``) mapped through ``cmap`` across all
            broken segments.
        data : DataFrame, Mapping, or None, optional
            Optional tabular container (pandas/Polars DataFrame, PyArrow Table,
            or column dict) used to resolve string column names.
        hue : array-like, str, or None, optional
            Optional categorical grouping variable coloring distinct groups.
        by : array-like, str, or None, optional
            Alias for ``hue`` accepting a 1D categorical array or a column name
            in ``data`` to split scatter points into color-cycled groups.
        color : str, tuple, or None, optional
            Explicit marker face color overriding ``c`` when ``c`` is omitted.
        cmap : str, Colormap, or None, optional
            Colormap name or :class:`Colormap` for scalar ``c`` values.
        vmin : float or None, optional
            Shared lower normalization bound for ``c`` across all panels.
        vmax : float or None, optional
            Shared upper normalization bound for ``c`` across all panels.
        marker : str or None, optional
            Marker glyph (e.g. ``'o'``, ``'^'``, ``'s'``, ``'D'``).
        alpha : float or array-like, default 1.0
            Marker opacity (scalar or per-point array in ``[0, 1]``).
        label : str or None, optional
            Deduplicated legend label string (or sequence of labels for grouped
            series) identifying the scatter dataset across all broken panels.
        zorder : int or None, optional
            Drawing order for the scatter markers.
        colorbar : bool, str, or None, optional
            When truthy (or a location string like ``'r'``), attach a shared
            colorbar via :meth:`colorbar`.
        colorbar_kw : dict or None, optional
            Additional keyword arguments forwarded to :meth:`colorbar`.
        legend : bool, str, or None, optional
            When truthy, attach a unified legend via :meth:`legend`.
        legend_kw : dict or None, optional
            Additional keyword arguments forwarded to :meth:`legend`.
        **kwargs : Any
            Additional keyword arguments forwarded to each underlying
            ``ax.scatter()`` call (e.g. ``edgecolor``, ``edgewidth``,
            ``norm``).

        Returns
        -------
        Mappable or _ArtistHandle
            Returns a shared :class:`Mappable` when numeric colormapping is
            active, otherwise an artist handle for legend integration.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> from plotato.sci_proj import broken_axes
        >>> rng = np.random.default_rng(4)
        >>> x = np.concatenate([rng.uniform(0.5, 4.5, 35), rng.uniform(45.0, 50.0, 20)])
        >>> y = np.concatenate([rng.normal(2.2, 0.35, 35), rng.normal(28.0, 1.4, 20)])
        >>> bax = broken_axes(ylims=[(0.0, 5.0), (22.0, 34.0)], refwidth=4.2)
        >>> m = bax.scatter(x, y, c=y, cmap="plasma", s=40, colorbar="r")
        >>> bax.format(xlabel="Dose ($D$, mg)", ylabel="Response ($R$, a.u.)")
        >>> bax.save("broken_axes_scatter.svg")
        """
        kw = dict(kwargs)
        if len(args) == 1 and data is None and _is_tabular_data_obj(args[0]):
            data = args[0]
        elif args:
            if len(args) > 4:
                raise TypeError(
                    f"scatter() takes at most 4 positional arguments (x, y, s, c), got {len(args)}"
                )
            pos = {"x": x, "y": y, "s": s, "c": c}
            for key, val in zip(("x", "y", "s", "c"), args):
                if pos[key] is not None:
                    raise TypeError(
                        f"scatter() got multiple values for argument {key!r}"
                    )
                pos[key] = val
            x, y, s, c = pos["x"], pos["y"], pos["s"], pos["c"]

        if y is None and x is not None and data is None:
            y = x
            y_probe = np.asarray(y)
            x = np.arange(
                y_probe.shape[0] if y_probe.ndim >= 1 else 1, dtype=np.float64
            )

        raw_cmap = first_not_none(cmap, kw.pop("colormap", None))
        cmap_opts = {k: kw.pop(k, None) for k in _CMAP_OPT_KEYS}
        eff_ec_c = _coerce_single_color(_pop_alias(kw, "edgecolor", "edgecolors", "ec"))
        resolved_ec = (
            None
            if (eff_ec_c is None or str(eff_ec_c).strip().lower() == "none")
            else str(eff_ec_c)
        )
        resolved_ew = _pop_alias(kw, "edgewidth", "linewidths", "linewidth", "lw")
        eff_label = first_not_none(kw.pop("labels", None), label)
        call_entries = self._resolve_call_cycle(
            kw.pop("cycle", None), kw.pop("cycle_kw", None)
        )

        eff_s = first_not_none(s, _pop_alias(kw, "size", "sizes", "ms", "markersize"))
        if data is not None and isinstance(eff_s, str):
            eff_s = extract_1d_values(data=data, key_or_values=eff_s)

        default_ms = (
            float(rc["lines.markersize"]) if rc.is_explicit("lines.markersize") else 6.0
        )
        global_s, _ = _resolve_scatter_sizes(
            eff_s,
            area_size=kw.pop("area_size", None),
            absolute_size=kw.pop("absolute_size", None),
            smin=kw.pop("smin", None),
            smax=kw.pop("smax", None),
            default_ms=default_ms,
        )
        if isinstance(alpha, (list, tuple, np.ndarray)):
            a_arr = np.asarray(alpha, dtype=np.float64).ravel()
            eff_alpha = float(np.nanmean(a_arr)) if a_arr.size else 1.0
        else:
            eff_alpha = float(np.asarray(alpha, dtype=np.float64))

        c_values: np.ndarray | None = None
        per_point_str_colors: list[str] | None = None
        resolved_color = _coerce_single_color(
            first_not_none(color, _pop_alias(kw, "fc", "facecolor", "facecolors"))
        )
        if (
            isinstance(resolved_color, (list, tuple))
            and len(resolved_color) > 0
            and isinstance(resolved_color[0], str)
        ):
            if len(resolved_color) > 1:
                per_point_str_colors = [str(v) for v in resolved_color]
            resolved_color = str(resolved_color[0])
        elif (
            isinstance(resolved_color, str) and resolved_color.strip().lower() == "none"
        ):
            resolved_color = "#00000000"

        if c is not None:
            if data is not None and isinstance(c, str):
                c_values = extract_1d_values(data=data, key_or_values=c)
            elif isinstance(c, str):
                resolved_color = c
            else:
                c_probe = np.asarray(c)
                if c_probe.dtype.kind in ("U", "S", "O"):
                    if c_probe.size > 0 and isinstance(c_probe.flat[0], str):
                        if c_probe.size > 1:
                            per_point_str_colors = [str(v) for v in c_probe.ravel()]
                        resolved_color = str(c_probe.flat[0])
                else:
                    c_values = _to_float_array(c_probe)

        ref_ax = self.axs[0, 0]
        global_mappable: Mappable | None = None
        if c_values is not None and c_values.ndim == 1:
            style_args = {
                "cmap": raw_cmap,
                "vmin": vmin,
                "vmax": vmax,
                "values_centers": cmap_opts["values"],
                "default_discrete": False,
                **{
                    k: v
                    for k, v in cmap_opts.items()
                    if k != "values"
                    and (
                        v is not None
                        or k in ("symmetric", "positive", "negative", "nozero")
                    )
                },
            }
            for bk in ("symmetric", "positive", "negative", "nozero"):
                style_args[bk] = bool(style_args.get(bk) or False)
            global_mappable = ref_ax._resolve_2d_style(c_values, **style_args)
            global_mappable._array = np.asarray(c_values, dtype=np.float64)
            global_mappable._sizes = global_s
            global_mappable._edgecolors = (
                np.empty((0, 4), dtype=np.float64) if resolved_ec is None else None
            )

        groups = extract_grouped_hue(data=data, x=x, y=y, hue=hue, by=by)
        hue_masks: list[np.ndarray] | None = None
        if (hue is not None or by is not None) and (
            c_values is not None
            or (global_s is not None and not np.isscalar(global_s))
            or per_point_str_colors is not None
        ):
            hue_arr = extract_1d_values(
                data=data, key_or_values=first_not_none(hue, by)
            )
            cand = [m for _, m in _hue_group_masks(hue_arr)]
            if len(cand) == len(groups):
                hue_masks = cand

        s_full = (
            _to_float_array(global_s).ravel()
            if (global_s is not None and not np.isscalar(global_s))
            else None
        )
        c_slices = (
            [c_values[m] for m in hue_masks]
            if (c_values is not None and hue_masks is not None)
            else [c_values] * len(groups)
        )
        s_slices = (
            [s_full[m] for m in hue_masks]
            if (
                s_full is not None
                and hue_masks is not None
                and s_full.size == hue_masks[0].size
            )
            else [global_s] * len(groups)
        )
        str_c_slices: list[list[str] | None] = (
            [
                [v for v, keep in zip(per_point_str_colors, m.tolist()) if keep]
                for m in hue_masks
            ]
            if (
                per_point_str_colors is not None
                and hue_masks is not None
                and len(per_point_str_colors) == hue_masks[0].size
            )
            else [per_point_str_colors] * len(groups)
        )

        last_color = resolved_color
        for idx, ((hue_label, grp), grp_c, grp_s, grp_str_c) in enumerate(
            zip(groups, c_slices, s_slices, str_c_slices)
        ):
            x_arr, y_arr = self._coerce_xy_pair(grp["x"], grp["y"], name="scatter")
            ent = call_entries[idx % len(call_entries)] if call_entries else {}
            grp_label = (
                str(hue_label)
                if hue_label is not None
                else (str(eff_label) if eff_label is not None else None)
            )
            grp_color = (
                resolved_color
                if resolved_color is not None
                else ent.get(
                    "color",
                    self._next_cycle_color()
                    if (grp_c is None and grp_str_c is None)
                    else None,
                )
            )
            grp_mk = first_not_none(marker, ent.get("marker"))
            cyc_ec = first_not_none(
                ent.get("edgecolors"), ent.get("edgecolor"), ent.get("ec")
            )
            grp_ec = first_not_none(
                resolved_ec,
                str(_coerce_single_color(cyc_ec)) if cyc_ec is not None else None,
            )
            grp_ew = first_not_none(
                resolved_ew, ent.get("linewidths"), ent.get("linewidth"), ent.get("lw")
            )
            if grp_ec is not None and grp_ew is None:
                grp_ew = 0.8
            grp_alpha = float(ent.get("alpha", eff_alpha))
            last_color = grp_color

            s_vec = (
                _to_float_array(grp_s).ravel()
                if (
                    grp_s is not None
                    and not np.isscalar(grp_s)
                    and np.asarray(grp_s).size == x_arr.size
                )
                else None
            )
            c_np = np.asarray(grp_c) if grp_c is not None else None
            c_is_1d = c_np is not None and c_np.ndim == 1 and c_np.size == x_arr.size
            c_is_rgba = (
                c_np is not None
                and c_np.ndim == 2
                and c_np.shape[0] == x_arr.size
                and c_np.shape[1] in (3, 4)
            )
            str_c_vec = (
                grp_str_c
                if (grp_str_c is not None and len(grp_str_c) == x_arr.size)
                else None
            )

            labeled = emitted = False
            for r in range(self._nrows):
                for c_idx in range(self._ncols):
                    mask = self._filter_points_mask(x_arr, y_arr, r, c_idx)
                    if not np.any(mask):
                        continue
                    ax = self.axs[r, c_idx]
                    sub_c = (
                        c_np[mask]
                        if (c_np is not None and (c_is_rgba or c_is_1d))
                        else (
                            [v for v, k in zip(str_c_vec, mask.tolist()) if k]
                            if str_c_vec is not None
                            else None
                        )
                    )
                    kw_sc = {
                        "s": s_vec[mask] if s_vec is not None else grp_s,
                        "color": grp_color if sub_c is None else None,
                        "c": sub_c,
                        "marker": grp_mk,
                        "edgecolor": grp_ec,
                        "edgewidth": grp_ew,
                        "alpha": grp_alpha,
                        "label": grp_label if not labeled else None,
                        "zorder": zorder,
                        "absolute_size": True,
                    }
                    if global_mappable is not None and c_is_1d:
                        if (
                            global_mappable.colormap in ref_ax._registered_cmaps
                            and global_mappable.colormap not in ax._registered_cmaps
                        ):
                            ax._registered_cmaps[global_mappable.colormap] = (
                                ref_ax._registered_cmaps[global_mappable.colormap]
                            )
                        extra_cmap = {
                            "cmap": global_mappable.colormap,
                            "vmin": global_mappable.vmin,
                            "vmax": global_mappable.vmax,
                            "norm": global_mappable.norm,
                            "levels": global_mappable.levels,
                            "extend": global_mappable.extend,
                            "discrete": cmap_opts["discrete"],
                        }
                    elif raw_cmap is not None or cmap_opts["cmap_kw"] is not None:
                        extra_cmap = {
                            "cmap": raw_cmap,
                            "vmin": vmin,
                            "vmax": vmax,
                            **{
                                k: (
                                    None
                                    if k == "norm" and cmap_opts["vcenter"] is not None
                                    else cmap_opts[k]
                                )
                                for k in (
                                    "cmap_kw",
                                    "vcenter",
                                    "norm",
                                    "norm_kw",
                                    "levels",
                                    "values",
                                    "discrete",
                                    "extend",
                                )
                            },
                        }
                    else:
                        extra_cmap = {}
                    kw_sc.update({k: v for k, v in extra_cmap.items() if v is not None})
                    ax.scatter(x_arr[mask], y_arr[mask], **kw_sc)
                    self._record_unbroken_values(x_arr[mask], y_arr[mask])
                    labeled = emitted = True

            self._sync_unbroken_limits()
            if grp_label is not None and not emitted:
                empty = np.empty(0, dtype=np.float64)
                axes_bridge(ref_ax).add_scatter(
                    empty,
                    empty,
                    sizes=grp_s if np.isscalar(grp_s) else default_ms**2,
                    color=grp_color,
                    c_values=None,
                    colormap=None,
                    vmin=None,
                    vmax=None,
                    marker=grp_mk,
                    edgecolor=grp_ec,
                    edgewidth=grp_ew,
                    alpha=grp_alpha,
                    label=grp_label,
                    zorder=zorder,
                )

        if global_mappable is not None:
            self._last_mappable = global_mappable
            if colorbar:
                self.colorbar(global_mappable, **(colorbar_kw or {}))
        if legend:
            self.legend(**(legend_kw or {}))
        if global_mappable is not None:
            return global_mappable
        return _ArtistHandle(
            ref_ax,
            kind="marker",
            label=eff_label if isinstance(eff_label, str) else None,
            color=last_color,
            edgecolor=resolved_ec,
            sizes=cast("SizeLike | None", global_s),
            alpha=eff_alpha,
        )
