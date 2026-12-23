"""Distribution, statistical, relational, and network plotting methods for Plotato Axes."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

from . import plot_types as _plot_types
from ._axes_helpers import (
    Mappable,
    _ArtistHandle,
    _ArtistList,
    _coerce_single_color,
    _normalize_hatch,
    _to_float_array,
)
from ._typing import Unpack, ViolinPlotExtraKwargs, ViolinSide
from .colors import Colormap, Cycle, resolve_cmap_name
from .data import (
    compute_dodged_offsets,
    encode_categories_with_order,
    extract_1d_values,
    extract_grouped_hue,
    extract_xy,
    is_sequence_of_sequences,
    to_numeric_or_categorical,
)
from .rc import rc

if TYPE_CHECKING:
    from .axes import Axes


class _AxesStatsMixin:
    """Distribution, statistical, relational, and network plotting methods for Plotato Axes."""

    def hist(
        self,
        x: Any = None,
        bins: int | None = None,
        range: tuple[float, float] | None = None,
        density: bool = False,
        cumulative: bool = False,
        orientation: str = "vertical",
        *,
        horizontal: bool | None = None,
        data: Any = None,
        hue: Any = None,
        by: Any = None,
        color: Any = None,
        fc: Any = None,
        facecolor: Any = None,
        edgecolor: str | None = None,
        ec: str | None = None,
        alpha: float = 0.85,
        label: Any = None,
        labels: Any = None,
        zorder: int | None = None,
        hatch: str | None = None,
        stacked: bool = False,
        stack: bool | None = None,
        fill: bool = True,
        histtype: str | None = None,
        linewidth: float | None = None,
        lw: float | None = None,
        cycle: Any = None,
        cycle_kw: dict[str, Any] | None = None,
        colorbar: Any = None,
        colorbar_kw: dict[str, Any] | None = None,
        legend: Any = None,
        legend_kw: dict[str, Any] | None = None,
        **extra_kwargs: Any,
    ) -> Axes:
        """Draw a 1D histogram with optional density normalization, stacking, and grouping.

        Parameters
        ----------
        x : array-like or sequence of arrays
            Sample values (or column name when ``data=`` is supplied).
        bins : int, optional
            Number of equal-width bins (auto-selected when omitted).
        density : bool, default False
            Normalize counts into a probability density integrating to 1.
        cumulative : bool, default False
            Plot cumulative counts/density.
        stacked, fill : bool, optional
            Stack multi-series histograms or draw outline-only steps (``fill=False``).

        Returns
        -------
        Axes
            This axes for chaining.

        Example
        -------
        >>> fig, ax = plt.subplots()
        >>> ax.hist(samples, bins=30, density=True, alpha=0.8)
        """
        import builtins as _builtins

        if label is None and labels is not None:
            label = labels
        if color is None:
            color = facecolor if facecolor is not None else fc

        eff_ht = str(histtype).strip().lower() if histtype is not None else None
        eff_stacked = (bool(stack) if stack is not None else bool(stacked)) or (
            eff_ht == "barstacked"
        )
        eff_ec = edgecolor if edgecolor is not None else ec
        eff_alpha = 0.85 if alpha is None else float(alpha)
        rust_bins: int | None = None
        if isinstance(bins, (int, np.integer)):
            bins_arg: Any = int(bins)
            rust_bins = int(bins)
        elif bins is None:
            bins_arg = 10
            rust_bins = None
        elif isinstance(bins, (list, tuple, np.ndarray)):
            b_arr = np.asarray(bins, dtype=np.float64).ravel()
            bins_arg = b_arr
            if b_arr.size >= 2:
                rust_bins = int(b_arr.size - 1)
                if range is None:
                    range = (float(b_arr[0]), float(b_arr[-1]))
        else:
            bins_arg = bins
            rust_bins = None
        is_horiz = (
            bool(horizontal)
            if horizontal is not None
            else str(orientation).strip().lower().startswith("h")
        )
        call_colors = self._resolve_call_cycle(cycle, cycle_kw)

        def _emit_step_hist(
            series_list: list[np.ndarray], series_labels: list[str | None]
        ) -> None:
            finite_parts = [v[np.isfinite(v)] for v in series_list if v.size > 0]
            if not finite_parts:
                return
            all_vals = np.concatenate(finite_parts)
            edges = np.histogram_bin_edges(all_vals, bins=bins_arg, range=range)
            bin_w = float(np.mean(np.diff(edges))) if edges.size >= 2 else 1.0
            total_area = (
                float(all_vals.size) * bin_w
                if density and all_vals.size > 0 and bin_w > 0.0
                else 1.0
            )
            default_cycle = Cycle(rc["cycle"])
            for idx, (v_arr, lbl) in enumerate(zip(series_list, series_labels)):
                counts, _ = np.histogram(v_arr[np.isfinite(v_arr)], bins=edges)
                vals_f = counts.astype(np.float64)
                if cumulative:
                    vals_f = np.cumsum(vals_f)
                if density and total_area > 0.0:
                    vals_f = vals_f / total_area
                s_col = (
                    eff_ec
                    if eff_ec is not None
                    else (
                        color
                        if color is not None
                        else (
                            call_colors[idx % len(call_colors)]
                            if call_colors
                            else default_cycle.color_at(idx)
                        )
                    )
                )
                self.stairs(
                    vals_f,
                    edges,
                    orientation="horizontal" if is_horiz else "vertical",
                    baseline=0.0,
                    fill=False,
                    color=s_col,
                    linewidth=1.1,
                    alpha=eff_alpha,
                    label=lbl,
                    zorder=zorder,
                )

        def _emit_stacked_hist(
            series_list: list[np.ndarray], series_labels: list[str | None]
        ) -> None:
            finite_parts = [v[np.isfinite(v)] for v in series_list if v.size > 0]
            if not finite_parts:
                return
            all_vals = np.concatenate(finite_parts)
            edges = np.histogram_bin_edges(all_vals, bins=bins_arg, range=range)
            centers = 0.5 * (edges[:-1] + edges[1:])
            bin_w = float(np.mean(np.diff(edges))) if edges.size >= 2 else 1.0
            total_area = (
                float(all_vals.size) * bin_w
                if density and all_vals.size > 0 and bin_w > 0.0
                else 1.0
            )
            cum_bottom = np.zeros(centers.size, dtype=np.float64)
            for idx, (v_arr, lbl) in enumerate(zip(series_list, series_labels)):
                counts, _ = np.histogram(v_arr[np.isfinite(v_arr)], bins=edges)
                vals_f = counts.astype(np.float64)
                if cumulative:
                    vals_f = np.cumsum(vals_f)
                if density and total_area > 0.0:
                    vals_f = vals_f / total_area
                s_col = (
                    color
                    if color is not None
                    else (call_colors[idx % len(call_colors)] if call_colors else None)
                )
                self._handle.add_bar(
                    self._id,
                    centers,
                    vals_f,
                    width=bin_w,
                    bottoms=cum_bottom.copy(),
                    horizontal=is_horiz,
                    color=s_col,
                    edgecolor=eff_ec,
                    edgewidth=None,
                    alpha=eff_alpha,
                    label=lbl,
                    category_labels=None,
                    zorder=zorder,
                    hatch=hatch,
                )
                cum_bottom = cum_bottom + vals_f

        def _emit_multi_bar_hist(
            series_list: list[np.ndarray],
            series_labels: list[str | None],
            *,
            dodged: bool,
        ) -> None:
            finite_parts = [v[np.isfinite(v)] for v in series_list if v.size > 0]
            if not finite_parts:
                return
            all_vals = np.concatenate(finite_parts)
            edges = np.histogram_bin_edges(all_vals, bins=bins_arg, range=range)
            centers = 0.5 * (edges[:-1] + edges[1:])
            bin_w = float(np.mean(np.diff(edges))) if edges.size >= 2 else 1.0
            if dodged:
                offsets, bar_w = compute_dodged_offsets(len(series_list), bin_w * 0.85)
            else:
                offsets = [0.0] * len(series_list)
                bar_w = bin_w
            for idx, (v_arr, lbl) in enumerate(zip(series_list, series_labels)):
                v_fin = v_arr[np.isfinite(v_arr)]
                counts, _ = np.histogram(v_fin, bins=edges)
                vals_f = counts.astype(np.float64)
                if cumulative:
                    vals_f = np.cumsum(vals_f)
                if density and v_fin.size > 0 and bin_w > 0.0:
                    vals_f = vals_f / (float(v_fin.size) * bin_w)
                s_col = (
                    color
                    if color is not None
                    else (call_colors[idx % len(call_colors)] if call_colors else None)
                )
                self._handle.add_bar(
                    self._id,
                    centers + offsets[idx],
                    vals_f,
                    width=bar_w,
                    bottoms=None,
                    horizontal=is_horiz,
                    color=s_col,
                    edgecolor=eff_ec,
                    edgewidth=None,
                    alpha=eff_alpha,
                    label=lbl,
                    category_labels=None,
                    zorder=zorder,
                    hatch=hatch,
                )

        if hue is not None or by is not None:
            groups = extract_grouped_hue(data=data, x=x, hue=hue, by=by)
            if eff_stacked:
                s_list: list[np.ndarray] = []
                s_lbls: list[str | None] = []
                for hue_label, grp in groups:
                    vals = grp["x"]
                    if vals is None:
                        raise ValueError("hist() requires values")
                    v_num, _, _ = to_numeric_or_categorical(vals)
                    s_list.append(np.asarray(v_num, dtype=np.float64))
                    s_lbls.append(
                        str(hue_label)
                        if hue_label is not None
                        else (
                            label
                            if isinstance(label, str) or label is None
                            else str(label)
                        )
                    )
                _emit_stacked_hist(s_list, s_lbls)
            else:
                for idx, (hue_label, grp) in enumerate(groups):
                    vals = grp["x"]
                    if vals is None:
                        raise ValueError("hist() requires values")
                    v_num, _, _ = to_numeric_or_categorical(vals)
                    s_col = (
                        color
                        if color is not None
                        else (
                            call_colors[idx % len(call_colors)] if call_colors else None
                        )
                    )
                    self._handle.add_histogram(
                        self._id,
                        v_num,
                        bins=rust_bins,
                        range=range,
                        density=bool(density),
                        cumulative=bool(cumulative),
                        horizontal=is_horiz,
                        color=s_col,
                        edgecolor=eff_ec,
                        alpha=eff_alpha,
                        label=str(hue_label)
                        if hue_label is not None
                        else (
                            label
                            if isinstance(label, str) or label is None
                            else str(label)
                        ),
                        zorder=zorder,
                        hatch=hatch,
                    )
            self._maybe_add_guides(
                None,
                colorbar=colorbar,
                colorbar_kw=colorbar_kw,
                legend=legend,
                legend_kw=legend_kw,
            )
            return self

        if data is None and is_sequence_of_sequences(x):
            seq = (
                list(x)
                if not isinstance(x, np.ndarray)
                else [x[:, i] for i in _builtins.range(x.shape[1])]
            )
            labels_seq = (
                [str(l) if l is not None else None for l in label]
                if isinstance(label, (list, tuple))
                else [label if isinstance(label, str) or label is None else str(label)]
                * len(seq)
            )
            s_list = [
                np.asarray(to_numeric_or_categorical(arr)[0], dtype=np.float64)
                for arr in seq
            ]
            if not fill or eff_ht == "step":
                _emit_step_hist(s_list, labels_seq)
            elif eff_stacked:
                _emit_stacked_hist(s_list, labels_seq)
            else:
                use_dodged = (eff_ht == "bar") or (eff_ht is None and eff_alpha >= 0.8)
                _emit_multi_bar_hist(s_list, labels_seq, dodged=use_dodged)
            self._maybe_add_guides(
                None,
                colorbar=colorbar,
                colorbar_kw=colorbar_kw,
                legend=legend,
                legend_kw=legend_kw,
            )
            return self

        vals = extract_1d_values(data=data, key_or_values=x)
        v_num, _, _ = to_numeric_or_categorical(vals)
        if not fill:
            _emit_step_hist(
                [np.asarray(v_num, dtype=np.float64)],
                [label if isinstance(label, str) or label is None else str(label)],
            )
            self._maybe_add_guides(
                None,
                colorbar=colorbar,
                colorbar_kw=colorbar_kw,
                legend=legend,
                legend_kw=legend_kw,
            )
            return self
        use_col = (
            color if color is not None else (call_colors[0] if call_colors else None)
        )
        self._handle.add_histogram(
            self._id,
            v_num,
            bins=rust_bins,
            range=range,
            density=bool(density),
            cumulative=bool(cumulative),
            horizontal=is_horiz,
            color=use_col,
            edgecolor=eff_ec,
            alpha=eff_alpha,
            label=label if isinstance(label, str) or label is None else str(label),
            zorder=zorder,
            hatch=hatch,
        )
        self._maybe_add_guides(
            None,
            colorbar=colorbar,
            colorbar_kw=colorbar_kw,
            legend=legend,
            legend_kw=legend_kw,
        )
        return self

    def histh(self, x: Any = None, bins: Any = None, **kwargs: Any) -> Axes:
        """Draw a horizontal histogram."""
        kwargs.pop("orientation", None)
        kwargs.pop("horizontal", None)
        if bins is not None and "bins" not in kwargs:
            kwargs["bins"] = bins
        return self.hist(x, orientation="horizontal", **kwargs)

    def _dist_plot_impl(
        self,
        kind: str,
        dataset: Any,
        positions: Any,
        width: float,
        horizontal: bool,
        data: Any,
        x: Any,
        y: Any,
        hue: Any,
        by: Any,
        color: str | None,
        edgecolor: str | None,
        alpha: float,
        label: str | None,
        labels: list[str] | None,
        zorder: int | None,
        extra_kwargs: dict[str, Any],
        call_colors: list[str] | None = None,
    ) -> Axes:
        add_fn = (
            self._handle.add_boxplot if kind == "box" else self._handle.add_violinplot
        )
        cycle_items = bool(extra_kwargs.get("_cycle_items", False))
        auto_width = bool(extra_kwargs.get("_auto_width", False))
        clean_extra = {k: v for k, v in extra_kwargs.items() if not k.startswith("_")}
        grouped_only_split = clean_extra.pop("split", False)
        has_hue = (hue is not None) or (by is not None)

        if data is not None or has_hue:
            val_col = y if y is not None else dataset
            cat_col = x
            if cat_col is not None and has_hue:
                groups = extract_grouped_hue(
                    data=data, x=cat_col, y=val_col, hue=hue, by=by
                )
                raw_x, _ = extract_xy(data=data, x=cat_col, y=val_col)
                if raw_x is None:
                    raise ValueError("x categories required when grouping with hue")
                _, ordered_cats = encode_categories_with_order(raw_x)
                base_positions = [float(i + 1) for i in range(len(ordered_cats))]

                native_grouped = getattr(
                    self._handle,
                    "add_grouped_boxplot" if kind == "box" else "add_grouped_violin",
                    None,
                )
                if native_grouped is not None:
                    hue_labels_list: list[str] = []
                    hue_matrix: list[list[np.ndarray]] = []
                    hue_colors: list[str] | None = None
                    if isinstance(color, (list, tuple)) and len(color) > 0:
                        hue_colors = [str(c) for c in color]
                    elif color is not None:
                        hue_colors = [str(color)]
                    elif call_colors:
                        hue_colors = [str(c) for c in call_colors]

                    for hue_label, grp in groups:
                        gx = grp["x"]
                        gy = grp["y"]
                        if gx is None or gy is None:
                            continue
                        gx_str = [str(v) for v in gx.tolist()]
                        row_cells: list[np.ndarray] = []
                        for cat_name in ordered_cats:
                            mask = np.array([v == cat_name for v in gx_str], dtype=bool)
                            vals = gy[mask]
                            if vals.size > 0:
                                v_num, _, _ = to_numeric_or_categorical(vals)
                                row_cells.append(v_num)
                            else:
                                row_cells.append(np.empty(0, dtype=np.float64))
                        hue_labels_list.append(
                            str(hue_label)
                            if hue_label is not None
                            else (str(label) if label is not None else "")
                        )
                        hue_matrix.append(row_cells)

                    grouped_extra = dict(clean_extra)
                    if kind == "violin":
                        grouped_extra["split"] = bool(grouped_only_split)
                    if "hatch" in grouped_extra:
                        grouped_extra["hatch"] = _normalize_hatch(
                            grouped_extra["hatch"]
                        )
                    native_grouped(
                        self._id,
                        ordered_cats,
                        hue_labels_list,
                        hue_matrix,
                        group_width=float(width),
                        horizontal=horizontal,
                        alpha=float(alpha),
                        category_centers=base_positions,
                        colors=hue_colors,
                        edgecolor=edgecolor,
                        zorder=zorder,
                        **grouped_extra,
                    )
                    return self

                offsets, dodged_w = compute_dodged_offsets(len(groups), float(width))

                for h_idx, (hue_label, grp) in enumerate(groups):
                    gx = grp["x"]
                    gy = grp["y"]
                    if gx is None or gy is None:
                        continue
                    gx_str = [str(v) for v in gx.tolist()]
                    sub_groups: list[np.ndarray] = []
                    sub_pos: list[float] = []
                    for c_idx, cat_name in enumerate(ordered_cats):
                        mask = np.array([v == cat_name for v in gx_str], dtype=bool)
                        vals = gy[mask]
                        if vals.size > 0:
                            v_num, _, _ = to_numeric_or_categorical(vals)
                            sub_groups.append(v_num)
                            sub_pos.append(base_positions[c_idx] + offsets[h_idx])
                    if sub_groups:
                        grp_col = (
                            color[h_idx % len(color)]
                            if isinstance(color, (list, tuple))
                            else (
                                color
                                if color is not None
                                else (
                                    call_colors[h_idx % len(call_colors)]
                                    if call_colors
                                    else None
                                )
                            )
                        )
                        add_fn(
                            self._id,
                            sub_groups,
                            positions=sub_pos,
                            width=dodged_w,
                            horizontal=horizontal,
                            color=grp_col,
                            edgecolor=edgecolor,
                            alpha=float(alpha),
                            label=str(hue_label) if hue_label is not None else label,
                            zorder=zorder,
                            **clean_extra,
                        )
                if horizontal:
                    self._handle.format_axes(
                        self._id, yticks=base_positions, yticklabels=ordered_cats
                    )
                else:
                    self._handle.format_axes(
                        self._id, xticks=base_positions, xticklabels=ordered_cats
                    )
                return self

            if has_hue:
                groups = extract_grouped_hue(data=data, x=val_col, hue=hue, by=by)
                grp_arrays = []
                grp_labels = []
                for hue_label, grp in groups:
                    if grp["x"] is not None:
                        v_num, _, _ = to_numeric_or_categorical(grp["x"])
                        grp_arrays.append(v_num)
                        grp_labels.append(str(hue_label))
                pos = (
                    positions
                    if positions is not None
                    else [float(i) for i in range(len(grp_arrays))]
                )
                if (call_colors or len(grp_arrays) > 1) and color is None:
                    for idx, (arr, p_i, glbl) in enumerate(
                        zip(grp_arrays, pos, grp_labels)
                    ):
                        add_fn(
                            self._id,
                            [arr],
                            positions=[p_i],
                            width=float(width),
                            horizontal=horizontal,
                            color=call_colors[idx % len(call_colors)]
                            if call_colors
                            else None,
                            edgecolor=edgecolor,
                            alpha=float(alpha),
                            label=glbl,
                            zorder=zorder,
                            **clean_extra,
                        )
                else:
                    add_fn(
                        self._id,
                        grp_arrays,
                        positions=pos,
                        width=float(width),
                        horizontal=horizontal,
                        color=color if not isinstance(color, (list, tuple)) else None,
                        edgecolor=edgecolor,
                        alpha=float(alpha),
                        label=label,
                        labels=grp_labels,
                        zorder=zorder,
                        **clean_extra,
                    )
                if horizontal:
                    self._handle.format_axes(
                        self._id, yticks=pos, yticklabels=grp_labels
                    )
                else:
                    self._handle.format_axes(
                        self._id, xticks=pos, xticklabels=grp_labels
                    )
                return self

            if cat_col is not None and val_col is not None:
                groups = extract_grouped_hue(data=data, x=val_col, hue=cat_col)
                grp_arrays = []
                grp_labels = []
                for cat_label, grp in groups:
                    if grp["x"] is not None:
                        v_num, _, _ = to_numeric_or_categorical(grp["x"])
                        grp_arrays.append(v_num)
                        grp_labels.append(str(cat_label))
                pos = (
                    positions
                    if positions is not None
                    else [float(i) for i in range(len(grp_arrays))]
                )
                if (call_colors or (kind == "violin" or cycle_items)) and color is None:
                    for idx, (arr, p_i, glbl) in enumerate(
                        zip(grp_arrays, pos, grp_labels)
                    ):
                        add_fn(
                            self._id,
                            [arr],
                            positions=[p_i],
                            width=float(width),
                            horizontal=horizontal,
                            color=call_colors[idx % len(call_colors)]
                            if call_colors
                            else None,
                            edgecolor=edgecolor,
                            alpha=float(alpha),
                            label=glbl,
                            zorder=zorder,
                            **clean_extra,
                        )
                else:
                    add_fn(
                        self._id,
                        grp_arrays,
                        positions=pos,
                        width=float(width),
                        horizontal=horizontal,
                        color=color if not isinstance(color, (list, tuple)) else None,
                        edgecolor=edgecolor,
                        alpha=float(alpha),
                        label=label,
                        labels=grp_labels,
                        zorder=zorder,
                        **clean_extra,
                    )
                if horizontal:
                    self._handle.format_axes(
                        self._id, yticks=pos, yticklabels=grp_labels
                    )
                else:
                    self._handle.format_axes(
                        self._id, xticks=pos, xticklabels=grp_labels
                    )
                return self

        # Direct arrays / sequence of arrays
        if dataset is None:
            raise ValueError("dataset or data= must be provided")
        if hasattr(dataset, "columns") and hasattr(dataset, "to_numpy"):
            if labels is None:
                labels = [str(c) for c in dataset.columns]
            raw_groups = [
                _to_float_array(dataset[c].to_numpy()).ravel() for c in dataset.columns
            ]
        elif isinstance(dataset, np.ndarray) and dataset.ndim == 2:
            ds_f = _to_float_array(dataset)
            raw_groups = [ds_f[:, i].ravel() for i in range(ds_f.shape[1])]
        elif isinstance(dataset, np.ndarray) and dataset.dtype == object:
            raw_groups = [_to_float_array(g).ravel() for g in dataset]
        elif is_sequence_of_sequences(dataset):
            raw_groups = [_to_float_array(g).ravel() for g in dataset]
        else:
            raw_groups = [_to_float_array(dataset).ravel()]

        pos_list = (
            [float(p) for p in positions]
            if positions is not None
            else [float(i) for i in range(len(raw_groups))]
        )
        eff_dist_w = float(width)
        if len(pos_list) >= 2 and auto_width:
            pos_diffs = np.diff(np.sort(np.asarray(pos_list, dtype=np.float64)))
            pos_diffs = pos_diffs[pos_diffs > 1e-12]
            if pos_diffs.size > 0:
                eff_dist_w = min(eff_dist_w, 0.45 * float(np.min(pos_diffs)))
        per_item_colors: list[str] | None = None
        cycle_each_item = False
        if isinstance(color, (list, tuple)):
            per_item_colors = [str(c) for c in color]
        elif call_colors and color is None:
            per_item_colors = list(call_colors)
        elif (
            color is None and len(raw_groups) > 1 and (kind == "violin" or cycle_items)
        ):
            cycle_each_item = True

        vec_alphas = alpha if isinstance(alpha, (list, tuple, np.ndarray)) else None
        raw_hatch = clean_extra.get("hatch")
        vec_hatches = (
            raw_hatch if isinstance(raw_hatch, (list, tuple, np.ndarray)) else None
        )
        if vec_hatches is not None:
            clean_extra = {k: v for k, v in clean_extra.items() if k != "hatch"}
        dist_handles: list[_ArtistHandle] = []

        if (
            per_item_colors is not None
            or cycle_each_item
            or vec_alphas is not None
            or vec_hatches is not None
        ):
            for idx, (arr, p_i) in enumerate(zip(raw_groups, pos_list)):
                glbl = (
                    labels[idx]
                    if (labels and idx < len(labels))
                    else (label if idx == 0 else None)
                )
                item_col = (
                    per_item_colors[idx % len(per_item_colors)]
                    if per_item_colors is not None
                    else (color if isinstance(color, str) else None)
                )
                item_alpha = (
                    float(vec_alphas[idx % len(vec_alphas)])
                    if vec_alphas is not None
                    else float(alpha)
                )
                item_extra = dict(clean_extra)
                if vec_hatches is not None and kind == "box":
                    item_extra["hatch"] = _normalize_hatch(
                        vec_hatches[idx % len(vec_hatches)]
                    )
                elif "hatch" in item_extra:
                    item_extra["hatch"] = _normalize_hatch(item_extra["hatch"])
                add_fn(
                    self._id,
                    [arr],
                    positions=[p_i],
                    width=eff_dist_w,
                    horizontal=horizontal,
                    color=item_col,
                    edgecolor=edgecolor,
                    alpha=item_alpha,
                    label=glbl,
                    zorder=zorder,
                    **item_extra,
                )
                dist_handles.append(
                    _ArtistHandle(
                        self, kind="patch", label=glbl, color=item_col, alpha=item_alpha
                    )
                )
        else:
            add_fn(
                self._id,
                raw_groups,
                positions=pos_list,
                width=eff_dist_w,
                horizontal=horizontal,
                color=color,
                edgecolor=edgecolor,
                alpha=float(alpha),
                label=label,
                labels=labels,
                zorder=zorder,
                **clean_extra,
            )
            for idx in range(len(raw_groups)):
                glbl = (
                    labels[idx]
                    if (labels and idx < len(labels))
                    else (label if idx == 0 else None)
                )
                dist_handles.append(
                    _ArtistHandle(
                        self, kind="patch", label=glbl, color=color, alpha=float(alpha)
                    )
                )
        if labels:
            if horizontal:
                self._handle.format_axes(
                    self._id, yticks=pos_list, yticklabels=list(labels)
                )
            else:
                self._handle.format_axes(
                    self._id, xticks=pos_list, xticklabels=list(labels)
                )
        elif pos_list:
            if horizontal:
                self._handle.format_axes(self._id, yticks=pos_list)
            else:
                self._handle.format_axes(self._id, xticks=pos_list)
        return _ArtistList(self, dist_handles)

    def boxplot(
        self,
        x: Any = None,
        positions: Any = None,
        widths: float | None = None,
        vert: bool = True,
        *,
        width: float | None = None,
        horizontal: bool | None = None,
        showfliers: bool = True,
        show_fliers: bool | None = None,
        showmeans: bool = False,
        show_means: bool | None = None,
        means: bool = False,
        mean: bool = False,
        medians: bool = False,
        median: bool = False,
        fill: bool | None = None,
        fillalpha: Any = None,
        data: Any = None,
        y: Any = None,
        hue: Any = None,
        by: Any = None,
        color: Any = None,
        fillcolor: Any = None,
        facecolor: Any = None,
        fc: Any = None,
        edgecolor: str | None = None,
        alpha: Any = 0.8,
        label: str | None = None,
        labels: list[str] | None = None,
        zorder: int | None = None,
        hatch: Any = None,
        hatches: Any = None,
        lw: float | None = None,
        linewidth: float | None = None,
        boxlw: Any = None,
        notch: bool = False,
        whis: Any = None,
        barstds: Any = None,
        boxstds: Any = None,
        shadestds: Any = None,
        whiskerprops: Mapping[str, Any] | None = None,
        boxprops: Mapping[str, Any] | None = None,
        medianprops: Mapping[str, Any] | None = None,
        meanprops: Mapping[str, Any] | None = None,
        cycle: Any = None,
        cycle_kw: dict[str, Any] | None = None,
        **extra_kwargs: Any,
    ) -> _ArtistList:
        """Draw a box-and-whisker plot with quartile boxes, whiskers, and optional outliers.

        Parameters
        ----------
        x : array-like or sequence of 1D arrays
            Distribution samples (or column name when ``data=`` is supplied).
        positions : sequence of float, optional
            Box center coordinates along the category axis.
        vert : bool, default True
            Draw vertical boxes when ``True`` or horizontal when ``False``.
        showfliers, showmeans : bool, optional
            Toggle outlier points and mean markers.
        data, hue, by : Any, optional
            Optional DataFrame container and dodged grouping variable.

        Returns
        -------
        _ArtistList
            Handle list for the drawn box plot series.

        Example
        -------
        >>> fig, ax = plt.subplots()
        >>> ax.boxplot([g1, g2, g3], labels=["A", "B", "C"])
        """
        # Detect UltraPlot (coords, datas) positional order
        if (
            data is None
            and y is None
            and x is not None
            and positions is not None
            and (
                (
                    isinstance(positions, np.ndarray)
                    and (positions.dtype == object or positions.ndim == 2)
                )
                or is_sequence_of_sequences(positions)
            )
        ):
            x, positions = positions, x

        w = width if width is not None else (widths if widths is not None else 0.5)
        horiz = bool(horizontal) if horizontal is not None else (not bool(vert))
        sf = show_fliers if show_fliers is not None else showfliers
        sm = bool(
            show_means if show_means is not None else (showmeans or means or mean)
        )
        call_colors = self._resolve_call_cycle(cycle, cycle_kw)
        eff_hatch = hatch if hatch is not None else hatches
        eff_color = (
            color
            if color is not None
            else (
                fillcolor
                if fillcolor is not None
                else (facecolor if facecolor is not None else fc)
            )
        )
        eff_fill = (
            bool(fill)
            if fill is not None
            else (
                eff_color is not None
                or call_colors is not None
                or hue is not None
                or by is not None
            )
        )
        if not eff_fill and eff_color is None:
            eff_color = "#FFFFFF"
            eff_alpha: Any = 1.0
        else:
            eff_alpha = fillalpha if fillalpha is not None else alpha

        if y is not None:
            dataset = None
            x_col = x
            y_col = y
        elif data is not None and isinstance(x, str):
            dataset = None
            x_col = None
            y_col = x
        else:
            dataset = x if data is None else None
            x_col = None
            y_col = None

        return self._dist_plot_impl(
            kind="box",
            dataset=dataset,
            positions=positions,
            width=w,
            horizontal=horiz,
            data=data,
            x=x_col,
            y=y_col,
            hue=hue,
            by=by,
            color=eff_color,
            edgecolor=edgecolor,
            alpha=eff_alpha,
            label=label,
            labels=labels,
            zorder=zorder,
            extra_kwargs={
                "show_fliers": bool(sf),
                "show_means": bool(sm),
                "hatch": eff_hatch,
                "_cycle_items": bool(eff_fill),
                "_auto_width": (width is None and widths is None),
            },
            call_colors=call_colors,
        )

    box = boxplot

    def boxh(self, data: Any = None, *args: Any, **kwargs: Any) -> _ArtistList:
        """Draw a horizontal box-and-whisker plot."""
        kwargs.pop("vert", None)
        kwargs.pop("horizontal", None)
        if "x" in kwargs or "y" in kwargs:
            return self.boxplot(*args, data=data, vert=False, **kwargs)
        return self.boxplot(data, *args, vert=False, **kwargs)

    boxploth = boxh

    def violinplot(
        self,
        dataset: Any = None,
        positions: Any = None,
        widths: float | None = None,
        vert: bool = True,
        *,
        width: float | None = None,
        horizontal: bool | None = None,
        side: ViolinSide = "both",
        split: bool = False,
        showmedians: bool = True,
        show_median: bool | None = None,
        show_box: bool = True,
        means: bool = False,
        mean: bool = False,
        medians: bool | None = None,
        median: bool | None = None,
        barstds: Any = None,
        boxstds: Any = None,
        shadestds: Any = None,
        whiskerprops: Mapping[str, Any] | None = None,
        boxprops: Mapping[str, Any] | None = None,
        medianprops: Mapping[str, Any] | None = None,
        meanprops: Mapping[str, Any] | None = None,
        hatch: Any = None,
        hatches: Any = None,
        fillalpha: Any = None,
        lw: float | None = None,
        linewidth: float | None = None,
        data: Any = None,
        x: Any = None,
        y: Any = None,
        hue: Any = None,
        by: Any = None,
        color: Any = None,
        fillcolor: Any = None,
        facecolor: Any = None,
        fc: Any = None,
        edgecolor: str | None = None,
        alpha: Any = 0.75,
        label: str | None = None,
        labels: list[str] | None = None,
        zorder: int | None = None,
        cycle: Any = None,
        cycle_kw: dict[str, Any] | None = None,
        **extra_kwargs: Unpack[ViolinPlotExtraKwargs],
    ) -> _ArtistList:
        """Draw a KDE violin plot with optional half/split violins and inner quartile boxes.

        Parameters
        ----------
        dataset : array-like or sequence of 1D arrays
            Distribution samples (or column name when ``data=`` is supplied).
        positions : sequence of float, optional
            Violin center coordinates along the category axis.
        side : {"both", "low", "high"}, default "both"
            Draw symmetric violins or half-violins on one side.
        split : bool, default False
            Combine two ``hue`` levels into opposing halves of each violin.
        showmedians, show_box : bool, default True
            Display median marker and compact inner IQR box.

        Returns
        -------
        _ArtistList
            Handle list for the drawn violin series.

        Example
        -------
        >>> fig, ax = plt.subplots()
        >>> ax.violinplot([g1, g2], side="both", showmedians=True)
        """
        if (
            data is None
            and y is None
            and dataset is not None
            and positions is not None
            and (
                (
                    isinstance(positions, np.ndarray)
                    and (positions.dtype == object or positions.ndim == 2)
                )
                or is_sequence_of_sequences(positions)
            )
        ):
            dataset, positions = positions, dataset

        w = width if width is not None else (widths if widths is not None else 0.7)
        horiz = bool(horizontal) if horizontal is not None else (not bool(vert))
        if medians is not None:
            smed = bool(medians)
        elif median is not None:
            smed = bool(median)
        elif show_median is not None:
            smed = bool(show_median)
        else:
            smed = bool(showmedians)
        call_colors = self._resolve_call_cycle(cycle, cycle_kw)
        eff_color = (
            color
            if color is not None
            else (
                fillcolor
                if fillcolor is not None
                else (facecolor if facecolor is not None else fc)
            )
        )
        eff_alpha = fillalpha if fillalpha is not None else alpha

        return self._dist_plot_impl(
            kind="violin",
            dataset=dataset,
            positions=positions,
            width=w,
            horizontal=horiz,
            data=data,
            x=x,
            y=y,
            hue=hue,
            by=by,
            color=eff_color,
            edgecolor=edgecolor,
            alpha=eff_alpha,
            label=label,
            labels=labels,
            zorder=zorder,
            extra_kwargs={
                "show_box": bool(show_box),
                "show_median": bool(smed),
                "side": str(side),
                "split": bool(split),
                "_auto_width": (width is None and widths is None),
            },
            call_colors=call_colors,
        )

    violin = violinplot

    def violinh(self, data: Any = None, *args: Any, **kwargs: Any) -> _ArtistList:
        """Draw a horizontal KDE violin plot."""
        kwargs.pop("vert", None)
        kwargs.pop("horizontal", None)
        if "x" in kwargs or "y" in kwargs:
            return self.violinplot(*args, data=data, vert=False, **kwargs)
        return self.violinplot(data, *args, vert=False, **kwargs)

    violinploth = violinh

    @staticmethod
    def _normalize_distribution_groups(
        data: Any,
    ) -> tuple[list[np.ndarray], list[str] | None]:
        """Normalize dict, DataFrame, 2D array, or sequence-of-arrays into `(groups, labels)`."""
        if hasattr(data, "columns") and hasattr(data, "iloc"):
            cols = [str(c) for c in data.columns]
            groups = [
                np.asarray(data[c], dtype=np.float64).ravel() for c in data.columns
            ]
            return groups, cols
        if isinstance(data, Mapping):
            labels = [str(k) for k in data.keys()]
            groups = [np.asarray(v, dtype=np.float64).ravel() for v in data.values()]
            return groups, labels
        if isinstance(data, np.ndarray) and data.ndim == 2:
            return [
                np.asarray(data[:, i], dtype=np.float64).ravel()
                for i in range(data.shape[1])
            ], None
        if is_sequence_of_sequences(data):
            return [np.asarray(g, dtype=np.float64).ravel() for g in data], None
        return [np.asarray(data, dtype=np.float64).ravel()], None

    @staticmethod
    def _normalize_color_list(colors: Any) -> list[str] | None:
        if colors is None:
            return None
        if isinstance(colors, str):
            return [colors]
        if isinstance(colors, Cycle):
            return list(colors.colors)
        if isinstance(colors, Sequence):
            return [str(c) for c in colors]
        return [str(colors)]

    def raincloud(
        self,
        data: Any,
        labels: Sequence[str] | None = None,
        horizontal: bool | None = None,
        *,
        orientation: str | None = None,
        positions: Sequence[float] | None = None,
        colors: Any = None,
        width: float = 0.38,
        box_width: float = 0.10,
        cloud_offset: float = 0.07,
        rain_offset: float = 0.24,
        jitter: float = 0.10,
        cloud_alpha: float | None = None,
        rain_alpha: float = 0.72,
        box_alpha: float = 0.92,
        alpha: float | None = None,
        marker_size: float | None = None,
        point_size: float | None = None,
        show_cloud: bool = True,
        show_box: bool = True,
        show_rain: bool | None = None,
        show_points: bool | None = None,
        show_means: bool = False,
        kde_points: int | None = None,
        gridsize: int | None = None,
        seed: int = 0,
        edgecolor: str | None = None,
        edgewidth: float = 1.0,
    ) -> Axes:
        """Draw a raincloud plot combining half-KDE clouds, compact IQR boxes, and jittered rain.

        Parameters
        ----------
        data : sequence of 1D arrays or mapping
            Sample distributions for each group.
        labels : sequence of str, optional
            Group tick labels.
        horizontal : bool, optional
            Draw horizontal rainclouds when ``True`` (default vertical).
        colors : sequence of str, optional
            Per-group fill colors.
        show_cloud, show_box, show_rain, show_means : bool, optional
            Toggle individual raincloud layers.

        Returns
        -------
        Axes
            This axes for chaining.

        Example
        -------
        >>> fig, ax = plt.subplots()
        >>> ax.raincloud([ctrl, treat], labels=["Control", "Treated"])
        """
        groups, auto_labels = self._normalize_distribution_groups(data)
        n_groups = len(groups)
        eff_labels = (
            [str(lbl) for lbl in labels]
            if labels is not None
            else (auto_labels if auto_labels is not None else None)
        )
        if eff_labels is not None and len(eff_labels) != n_groups:
            raise ValueError(
                f"labels length ({len(eff_labels)}) != number of groups ({n_groups})"
            )
        pos_arr: np.ndarray | None = None
        if positions is not None:
            pos_arr = np.asarray(positions, dtype=np.float64).ravel()
            if pos_arr.size != n_groups:
                raise ValueError(
                    f"positions length ({pos_arr.size}) != number of groups ({n_groups})"
                )

        if orientation is not None:
            eff_horizontal = str(orientation).strip().lower().startswith("h")
        elif horizontal is not None:
            eff_horizontal = bool(horizontal)
        else:
            eff_horizontal = True

        eff_cloud_alpha = (
            float(cloud_alpha)
            if cloud_alpha is not None
            else (float(alpha) if alpha is not None else 0.68)
        )
        eff_marker_size = (
            float(marker_size)
            if marker_size is not None
            else (float(point_size) if point_size is not None else 14.0)
        )
        eff_show_rain = (
            bool(show_rain)
            if show_rain is not None
            else (bool(show_points) if show_points is not None else True)
        )
        eff_kde_points = (
            int(kde_points)
            if kde_points is not None
            else (int(gridsize) if gridsize is not None else 128)
        )
        color_list = self._normalize_color_list(colors)

        self._handle.add_raincloud(
            self._id,
            groups,
            labels=eff_labels,
            horizontal=eff_horizontal,
            width=float(width),
            box_width=float(box_width),
            cloud_offset=float(cloud_offset),
            rain_offset=float(rain_offset),
            jitter=float(jitter),
            cloud_alpha=eff_cloud_alpha,
            rain_alpha=float(rain_alpha),
            box_alpha=float(box_alpha),
            marker_size=eff_marker_size,
            show_cloud=bool(show_cloud),
            show_box=bool(show_box),
            show_rain=eff_show_rain,
            show_means=bool(show_means),
            kde_points=eff_kde_points,
            seed=int(seed),
            positions=pos_arr,
            colors=color_list,
            edgecolor=str(edgecolor) if edgecolor is not None else None,
            edgewidth=float(edgewidth),
        )
        return self

    def sankey(self, flows: Any = None, **kwargs: Any) -> Any:
        """Draw a Sankey flow diagram with cubic-Bezier ribbons and labeled node bars.

        Parameters
        ----------
        flows : sequence of tuples or dict, optional
            Directed flow edges ``(source, target, value)`` or structured flow spec.
        **kwargs : Any
            Node colors, ribbon alpha, pad, and label formatting options.

        Returns
        -------
        Axes or Any
            This axes (or Sankey handle).

        Example
        -------
        >>> fig, ax = plt.subplots()
        >>> ax.sankey([("Solar", "Grid", 40), ("Wind", "Grid", 35), ("Grid", "Homes", 75)])
        """
        from . import extra_plots as _extra_plots

        return _extra_plots.sankey(self, flows, **kwargs)

    def treemap(self, values: Any, **kwargs: Any) -> Axes:
        """Draw a squarified treemap partitioning area proportionally to ``values``.

        Parameters
        ----------
        values : sequence of float
            Positive weights determining each tile's area.
        **kwargs : Any
            Optional ``labels``, ``colors``, ``cmap``, ``pad``, and ``alpha`` options.

        Returns
        -------
        Axes
            This axes for chaining.

        Example
        -------
        >>> fig, ax = plt.subplots()
        >>> ax.treemap([45, 30, 15, 10], labels=["A", "B", "C", "D"])
        """
        from . import extra_plots as _extra_plots

        return _extra_plots.treemap(self, values, **kwargs)

    def ribbon(self, matrix_or_dict: Any, **kwargs: Any) -> Axes:
        """Draw ranked smooth category ribbons or bipartite/alluvial flows."""
        from . import extra_plots as _extra_plots

        return _extra_plots.ribbon(self, matrix_or_dict, **kwargs)

    def hist2d(self, x: Any, y: Any, bins: Any = 25, **kwargs: Any) -> Mappable:
        """Draw a 2D histogram."""
        return _plot_types.hist2d(self, x, y, bins=bins, **kwargs)

    def kde(self, data: Any, **kwargs: Any) -> Axes:
        """Draw a Gaussian kernel density estimate curve."""
        return _plot_types.kde(self, data, **kwargs)

    def radar(
        self, values: Any, labels: Sequence[str] | None = None, **kwargs: Any
    ) -> Axes:
        """Draw a multi-variable radar (spider) chart with closed polygonal spokes.

        Parameters
        ----------
        values : 1D or 2D array-like
            Metric values per axis (rows represent separate series when 2D).
        labels : sequence of str, optional
            Axis spoke labels around the perimeter.
        **kwargs : Any
            Optional ``series_labels``, ``colors``, ``alpha``, ``linewidth``, and ``fill``.

        Returns
        -------
        Axes
            This axes for chaining.

        Example
        -------
        >>> fig, ax = plt.subplots()
        >>> ax.radar([0.9, 0.7, 0.8, 0.6, 0.85], labels=["Speed", "Acc", "Mem", "IO", "UX"])
        """
        from . import extra_plots as _extra_plots

        return _extra_plots.radar(self, values, labels=labels, **kwargs)

    radar_chart = radar

    spider = radar

    def parallel_coords(
        self, data: Any, columns: Sequence[str] | None = None, **kwargs: Any
    ) -> Axes:
        """Draw a parallel coordinates plot across multidimensional numeric features.

        Parameters
        ----------
        data : 2D array-like or DataFrame
            Observations (rows) across features (columns).
        columns : sequence of str, optional
            Axis labels for each parallel vertical column.
        **kwargs : Any
            Optional ``hue``/``colors``, ``alpha``, ``linewidth``, and ``normalize``.

        Returns
        -------
        Axes
            This axes for chaining.

        Example
        -------
        >>> fig, ax = plt.subplots()
        >>> ax.parallel_coords(matrix, columns=["F1", "F2", "F3", "F4"])
        """
        from . import extra_plots as _extra_plots

        return _extra_plots.parallel_coords(self, data, columns=columns, **kwargs)

    parallel_coordinates = parallel_coords

    def beeswarm(self, *args: Any, **kwargs: Any) -> Axes:
        """Draw a non-overlapping categorical beeswarm scatter plot.

        Parameters
        ----------
        *args : array-like
            Sequence of 1D group arrays (or use ``data=``, ``x=``, ``y=``, ``hue=``).
        **kwargs : Any
            Optional ``labels``, ``colors``, ``s``/``size``, ``alpha``, and ``horizontal``.

        Returns
        -------
        Axes
            This axes for chaining.

        Example
        -------
        >>> fig, ax = plt.subplots()
        >>> ax.beeswarm([g1, g2, g3], labels=["Ctrl", "Low", "High"])
        """
        from . import extra_plots as _extra_plots

        return _extra_plots.beeswarm(self, *args, **kwargs)

    def volcano(
        self,
        log2fc: Any,
        pvalues: Any,
        labels: Any = None,
        *,
        fc_thresh: float = 1.0,
        p_thresh: float = 0.05,
        top_n_labels: int = 10,
        up_color: Any = None,
        down_color: Any = None,
        ns_color: Any = None,
        marker_size: float = 22.0,
        ns_marker_size: float = 14.0,
        alpha: float = 0.88,
        ns_alpha: float = 0.50,
        show_thresholds: bool = True,
        label_fontsize: float = 7.5,
        up_label: str = "Up",
        down_label: str = "Down",
        ns_label: str = "NS",
        legend: Any = None,
        legend_kw: dict[str, Any] | None = None,
    ) -> Axes:
        """Draw a differential-expression volcano plot (``log2fc`` vs ``-log10(pvalues)``).

        Parameters
        ----------
        log2fc : array-like
            Log2 fold-change values for each feature/gene.
        pvalues : array-like
            Statistical p-values (plotted as ``-log10(p)`` on the y-axis).
        labels : sequence of str, optional
            Feature names; the top ``top_n_labels`` significant hits are annotated.
        fc_thresh : float, default 1.0
            Absolute fold-change significance cutoff.
        p_thresh : float, default 0.05
            P-value significance threshold.

        Returns
        -------
        Axes
            This axes for chaining.

        Example
        -------
        >>> fig, ax = plt.subplots()
        >>> ax.volcano(log2fc, pvals, labels=genes, fc_thresh=1.0, p_thresh=0.05)
        """
        lbl_list = [str(s) for s in labels] if labels is not None else None
        self._handle.add_volcano(
            self._id,
            log2fc,
            pvalues,
            labels=lbl_list,
            fc_thresh=float(fc_thresh),
            p_thresh=float(p_thresh),
            top_n_labels=int(top_n_labels),
            up_color=_coerce_single_color(up_color),
            down_color=_coerce_single_color(down_color),
            ns_color=_coerce_single_color(ns_color),
            marker_size=float(marker_size),
            ns_marker_size=float(ns_marker_size),
            alpha=float(alpha),
            ns_alpha=float(ns_alpha),
            show_thresholds=bool(show_thresholds),
            label_fontsize=float(label_fontsize),
            up_label=str(up_label),
            down_label=str(down_label),
            ns_label=str(ns_label),
        )
        if legend is not None and legend is not False:
            self._maybe_add_guides(None, legend=legend, legend_kw=legend_kw)
        return self

    def forest(
        self,
        labels: Any,
        estimates: Any,
        ci_low: Any,
        ci_high: Any,
        *,
        weights: Any = None,
        is_summary: Any = None,
        null_value: float = 0.0,
        show_null_line: bool = True,
        show_ci_text: bool = True,
        decimals: int = 2,
        show_pooled: bool = False,
        pooled_label: str = "Overall",
        pooled_override: tuple[float, float, float] | None = None,
        color: Any = None,
        summary_color: Any = None,
        min_marker_size: float = 24.0,
        max_marker_size: float = 120.0,
        whisker_linewidth: float = 1.3,
        capsize: float = 3.0,
        fontsize: float = 8.0,
        xlabel: str | None = None,
    ) -> Axes:
        """Draw a meta-analysis / effect-size forest plot with CI whiskers and weight-scaled squares.

        Parameters
        ----------
        labels : sequence of str
            Study or model labels listed along the y-axis.
        estimates, ci_low, ci_high : array-like
            Point estimates and lower/upper confidence interval bounds.
        weights : array-like, optional
            Optional study weights scaling square marker sizes.
        null_value : float, default 0.0
            Vertical reference line value (e.g. ``0.0`` for mean diff, ``1.0`` for odds ratio).
        show_pooled : bool, default False
            Compute and draw an inverse-variance pooled summary diamond.

        Returns
        -------
        Axes
            This axes for chaining.

        Example
        -------
        >>> fig, ax = plt.subplots()
        >>> ax.forest(["S1", "S2"], [0.4, 0.8], [0.1, 0.4], [0.7, 1.2], show_pooled=True)
        """
        lbl_list = [str(s) for s in labels]
        summary_flags = (
            [bool(v) for v in is_summary] if is_summary is not None else None
        )
        pooled_tup = (
            (
                float(pooled_override[0]),
                float(pooled_override[1]),
                float(pooled_override[2]),
            )
            if pooled_override is not None
            else None
        )
        self._handle.add_forest(
            self._id,
            lbl_list,
            estimates,
            ci_low,
            ci_high,
            weights=weights,
            is_summary=summary_flags,
            null_value=float(null_value),
            show_null_line=bool(show_null_line),
            show_ci_text=bool(show_ci_text),
            decimals=int(decimals),
            show_pooled=bool(show_pooled),
            pooled_label=str(pooled_label),
            pooled_override=pooled_tup,
            color=_coerce_single_color(color),
            summary_color=_coerce_single_color(summary_color),
            min_marker_size=float(min_marker_size),
            max_marker_size=float(max_marker_size),
            whisker_linewidth=float(whisker_linewidth),
            capsize=float(capsize),
            fontsize=float(fontsize),
            xlabel=str(xlabel) if xlabel is not None else None,
        )
        return self

    def qqplot(
        self,
        samples: Any,
        *,
        quartile_line: bool = True,
        show_ci: bool = True,
        ci_level: float = 0.95,
        point_color: Any = None,
        line_color: Any = None,
        band_color: Any = None,
        marker_size: float = 20.0,
        linewidth: float = 1.4,
        alpha: float = 0.82,
        band_alpha: float = 0.18,
        legend: Any = None,
        legend_kw: dict[str, Any] | None = None,
    ) -> Axes:
        """Draw a Normal Q-Q plot with reference line and pointwise confidence envelope.

        Parameters
        ----------
        samples : array-like
            1D empirical sample observations.
        quartile_line : bool, default True
            Fit reference line through Q1/Q3 quartiles (OLS fit when ``False``).
        show_ci : bool, default True
            Shade the pointwise normal-order confidence band.
        ci_level : float, default 0.95
            Confidence level for the shaded envelope.

        Returns
        -------
        Axes
            This axes for chaining.

        Example
        -------
        >>> fig, ax = plt.subplots()
        >>> ax.qqplot(residuals, ci_level=0.95)
        """
        self._handle.add_qqplot(
            self._id,
            samples,
            quartile_line=bool(quartile_line),
            show_ci=bool(show_ci),
            ci_level=float(ci_level),
            point_color=_coerce_single_color(point_color),
            line_color=_coerce_single_color(line_color),
            band_color=_coerce_single_color(band_color),
            marker_size=float(marker_size),
            linewidth=float(linewidth),
            alpha=float(alpha),
            band_alpha=float(band_alpha),
        )
        if legend is not None and legend is not False:
            self._maybe_add_guides(None, legend=legend, legend_kw=legend_kw)
        return self

    def bland_altman(
        self,
        m1: Any,
        m2: Any,
        *,
        loa_sd: float = 1.96,
        show_band: bool = True,
        show_annotations: bool = True,
        decimals: int = 2,
        point_color: Any = None,
        mean_color: Any = None,
        loa_color: Any = None,
        band_color: Any = None,
        marker_size: float = 24.0,
        alpha: float = 0.80,
        band_alpha: float = 0.10,
        fontsize: float = 7.8,
        legend: Any = None,
        legend_kw: dict[str, Any] | None = None,
    ) -> Axes:
        """Draw a Bland-Altman method-agreement plot (``(m1 + m2) / 2`` vs ``m1 - m2``).

        Parameters
        ----------
        m1, m2 : array-like
            Paired measurements from two instruments or methods.
        loa_sd : float, default 1.96
            Standard-deviation multiplier for upper/lower limits of agreement.
        show_band, show_annotations : bool, default True
            Shade the limits-of-agreement band and annotate bias/LoA values.

        Returns
        -------
        Axes
            This axes for chaining.

        Example
        -------
        >>> fig, ax = plt.subplots()
        >>> ax.bland_altman(method_a, method_b, loa_sd=1.96)
        """
        self._handle.add_bland_altman(
            self._id,
            m1,
            m2,
            loa_sd=float(loa_sd),
            show_band=bool(show_band),
            show_annotations=bool(show_annotations),
            decimals=int(decimals),
            point_color=_coerce_single_color(point_color),
            mean_color=_coerce_single_color(mean_color),
            loa_color=_coerce_single_color(loa_color),
            band_color=_coerce_single_color(band_color),
            marker_size=float(marker_size),
            alpha=float(alpha),
            band_alpha=float(band_alpha),
            fontsize=float(fontsize),
        )
        if legend is not None and legend is not False:
            self._maybe_add_guides(None, legend=legend, legend_kw=legend_kw)
        return self

    def ridgeline(
        self,
        data: Any,
        labels: Sequence[str] | None = None,
        overlap: float = 1.5,
        *,
        bandwidth: float | None = None,
        bw: float | None = None,
        show_medians: bool = False,
        cmap: Any = None,
        colors: Any = None,
        facecolor: Any = None,
        fc: Any = None,
        color: Any = None,
        alpha: float = 0.85,
        edgecolor: Any = None,
        ec: Any = None,
        linewidth: float = 1.1,
        lw: float | None = None,
        kde_points: int = 160,
        points: int | None = None,
        normalize_each: bool = True,
        baseline_step: float = 1.0,
        positions: Sequence[float] | None = None,
        **kwargs: Any,
    ) -> list[Any]:
        """Draw a stacked overlapping KDE ridgeline (joy) plot.

        Parameters
        ----------
        data : sequence of 1D arrays or mapping
            Sample arrays for each stacked ridge.
        labels : sequence of str, optional
            Labels along the vertical ridge axis.
        overlap : float, default 1.5
            Vertical peak height relative to baseline spacing (values > 1 overlap).
        cmap, colors, alpha : Any, optional
            Colormap or explicit per-ridge fill colors and opacity.
        show_medians : bool, default False
            Draw vertical median ticks inside each density curve.

        Returns
        -------
        list[Any]
            Handles for the rendered ridge curves.

        Example
        -------
        >>> fig, ax = plt.subplots()
        >>> ax.ridgeline([s1, s2, s3], labels=["Jan", "Feb", "Mar"], overlap=1.6)
        """
        legacy_keys = (
            "hist",
            "bins",
            "histtype",
            "horizontal",
            "height",
            "fill",
            "linestyle",
            "ls",
            "bw_method",
            "kde_kw",
            "hist_kw",
            "norm",
            "vmin",
            "vmax",
            "colorbar",
            "colorbar_kw",
        )
        if any(kwargs.get(k) is not None for k in legacy_keys):
            from . import extra_plots as _extra_plots

            return _extra_plots.ridgeline(
                self,
                data,
                labels=labels,
                overlap=overlap,
                colors=colors,
                alpha=alpha,
                edgecolor=edgecolor if edgecolor is not None else "#22252A",
                linewidth=linewidth,
                bw=bandwidth if bandwidth is not None else bw,
                cmap=cmap,
                facecolor=facecolor,
                fc=fc,
                ec=ec,
                lw=lw,
                color=color,
                positions=positions,
                points=points if points is not None else kde_points,
                **kwargs,
            )

        groups, auto_labels = self._normalize_distribution_groups(data)
        n_groups = len(groups)
        eff_labels = (
            [str(lbl) for lbl in labels]
            if labels is not None
            else (auto_labels if auto_labels is not None else None)
        )
        if eff_labels is not None and len(eff_labels) != n_groups:
            raise ValueError(
                f"Number of labels ({len(eff_labels)}) must match number of distributions ({n_groups})"
            )
        if n_groups == 0 or not any(np.any(np.isfinite(g)) for g in groups):
            raise ValueError("No valid distributions to plot")

        pos_arr: np.ndarray | None = None
        if positions is not None:
            pos_arr = np.asarray(positions, dtype=np.float64).ravel()
            if pos_arr.size != n_groups:
                raise ValueError(
                    f"Number of positions ({pos_arr.size}) must match number of distributions ({n_groups})"
                )

        eff_bw = bandwidth if bandwidth is not None else bw
        eff_ec = edgecolor if ec is None else ec
        eff_lw = float(lw) if lw is not None else float(linewidth)
        eff_pts = int(points) if points is not None else int(kde_points)

        eff_colors_raw = (
            facecolor
            if facecolor is not None
            else (fc if fc is not None else (colors if colors is not None else color))
        )
        color_list = self._normalize_color_list(eff_colors_raw)

        cmap_name: str | None = None
        if cmap is not None:
            if isinstance(cmap, Colormap):
                cmap_name = cmap.to_plotato_name()
            else:
                cmap_name = resolve_cmap_name(str(cmap))

        self._handle.add_ridgeline(
            self._id,
            groups,
            labels=eff_labels,
            overlap=float(overlap),
            bandwidth=float(eff_bw) if eff_bw is not None else None,
            show_medians=bool(show_medians),
            cmap=cmap_name,
            colors=color_list,
            alpha=float(alpha),
            edgecolor=str(eff_ec) if eff_ec is not None else None,
            linewidth=eff_lw,
            kde_points=eff_pts,
            normalize_each=bool(normalize_each),
            baseline_step=float(baseline_step),
            positions=pos_arr,
        )
        return [
            {
                "axes": self,
                "index": i,
                "label": eff_labels[i] if eff_labels is not None else "",
            }
            for i in range(n_groups)
        ]

    joyplot = ridgeline

    def ridgelineh(self, dataset: Any, **kwargs: Any) -> Axes:
        """Draw a horizontal overlapping KDE ridgeline plot."""
        from . import extra_plots as _extra_plots

        return _extra_plots.ridgelineh(self, dataset, **kwargs)

    def bxp(self, bxpstats: Any, **kwargs: Any) -> Axes:
        """Draw box-and-whisker plots from precomputed summary statistics dicts."""
        from . import extra_plots as _extra_plots

        return _extra_plots.bxp(self, bxpstats, **kwargs)

    def chord(self, matrix: Any, **kwargs: Any) -> Axes:
        """Draw a circular chord diagram showing weighted flows between nodes.

        Parameters
        ----------
        matrix : 2D square array-like
            ``(N, N)`` non-negative flow or interaction matrix.
        **kwargs : Any
            Optional ``labels``, ``colors``, ``cmap``, ``alpha``, and ``pad_deg``.

        Returns
        -------
        Axes
            This axes for chaining.

        Example
        -------
        >>> fig, ax = plt.subplots()
        >>> ax.chord([[0, 5, 2], [3, 0, 4], [1, 6, 0]], labels=["A", "B", "C"])
        """
        from . import extra_plots as _extra_plots

        return _extra_plots.chord(self, matrix, **kwargs)

    chord_diagram = chord

    def graph(self, edges_or_adj: Any, **kwargs: Any) -> Axes:
        """Draw a network graph with spring, circular, or spectral layout."""
        from . import extra_plots as _extra_plots

        return _extra_plots.graph(self, edges_or_adj, **kwargs)

    def phylogeny(self, tree: Any, **kwargs: Any) -> Axes:
        """Draw a phylogenetic tree from a Newick string or nested dict."""
        from . import extra_plots as _extra_plots

        return _extra_plots.phylogeny(self, tree, **kwargs)

    def circos(self, chromosomes: Any, **kwargs: Any) -> Any:
        """Render a circular genomic Circos ideogram with concentric tracks and synteny ribbons."""
        use_legacy = any(k in kwargs for k in ("links", "colors", "fontsize"))
        if not use_legacy and "tracks" in kwargs and kwargs["tracks"] is not None:
            for trk in kwargs["tracks"]:
                if not isinstance(trk, Mapping):
                    continue
                tkind = str(trk.get("kind", trk.get("type", ""))).strip().lower()
                if tkind in ("bed", "heatmap", "chord"):
                    use_legacy = True
                    break
                raw_data = trk.get("data")
                if isinstance(raw_data, (list, tuple)) and raw_data:
                    first = raw_data[0]
                    if (
                        isinstance(first, (list, tuple))
                        and len(first) >= 4
                        and isinstance(first[3], (int, float, np.number))
                        and not isinstance(first[3], bool)
                    ):
                        use_legacy = True
                        break
        if use_legacy:
            from . import extra_plots as _extra_plots

            return _extra_plots.circos(self, chromosomes, **kwargs)
        from .bio import cytometry_circos as _cytometry_circos

        return _cytometry_circos.circos(self, chromosomes, **kwargs)

    def circos_bed(self, sectors: Any, bed_records: Any, **kwargs: Any) -> Axes:
        """Draw a Circos plot with genomic BED interval tracks."""
        from . import extra_plots as _extra_plots

        return _extra_plots.circos_bed(self, sectors, bed_records, **kwargs)

    def bed(self, bed_records: Any, **kwargs: Any) -> Axes:
        """Draw a linear genomic BED interval track."""
        from . import extra_plots as _extra_plots

        return _extra_plots.bed(self, bed_records, **kwargs)

    def ecdf(self, data: Any, **kwargs: Any) -> Axes:
        """Draw an empirical cumulative distribution function."""
        from . import extra_plots as _extra_plots

        return _extra_plots.ecdf(self, data, **kwargs)
