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
        r"""Draw a 1D histogram with optional density normalization, stacking, and grouping.

        Bins one or more sample distributions into equal-width bins and renders
        filled bars or step outlines, supporting vertical or horizontal
        orientation, DataFrame ``hue``/``by`` grouping, and automatic guides.

        Parameters
        ----------
        x : 1D array-like, sequence of 1D arrays, 2D array, str, or None, optional
            Sample values to bin (or column name when ``data`` is supplied).
        bins : int or None, optional
            Number of equal-width bins across ``range`` (automatically chosen
            when ``None``).
        range : tuple of (float, float) or None, optional
            Explicit ``(vmin, vmax)`` binning bounds; inferred from finite data
            when ``None``.
        density : bool, default False
            If ``True``, normalize bar areas into a probability density
            integrating to ``1.0``.
        cumulative : bool, default False
            If ``True``, accumulate bin counts or density from left to right.
        orientation : {'vertical', 'horizontal'}, default 'vertical'
            Direction of histogram bars (``'horizontal'`` plots bins along y).
        horizontal : bool or None, optional
            Boolean shortcut overriding ``orientation`` when set.
        data : DataFrame or mapping of str to array-like, optional
            Tabular container from which ``x``, ``hue``, and ``by`` columns are
            resolved.
        hue : str or array-like or None, optional
            Grouping variable splitting observations into multiple overlaid or
            stacked histograms.
        by : str or array-like or None, optional
            Alias for ``hue`` specifying the categorical grouping variable.
        color : str, sequence of str, or Cycle, optional
            Bar fill color or per-group color palette.
        fc : str, sequence of str, or None, optional
            Short alias for ``facecolor`` specifying histogram fill color(s).
        facecolor : str, sequence of str, or None, optional
            Explicit fill color(s) overriding ``color``.
        edgecolor : str or None, optional
            Bar/step outline stroke color (overridden by ``ec``).
        ec : str or None, optional
            Short alias for ``edgecolor``.
        alpha : float, default 0.85
            Fill opacity in ``[0, 1]``.
        label : str or sequence of str or None, optional
            Legend label(s) for single or multi-series histograms.
        labels : sequence of str or None, optional
            Explicit per-series legend labels overriding ``label``.
        zorder : int or None, optional
            Drawing order relative to other artists.
        hatch : str or None, optional
            Hatching pattern applied to filled histogram bars.
        stacked : bool, default False
            If ``True``, stack multi-series histograms cumulatively per bin.
        stack : bool or None, optional
            Alias overriding ``stacked`` when provided.
        fill : bool, default True
            Whether to fill histogram bars (set ``False`` for step outlines).
        histtype : {'bar', 'barstacked', 'step', 'stepfilled'} or None, optional
            Matplotlib-style histogram rendering mode overriding ``fill`` and
            ``stacked`` when specified.
        linewidth : float or None, optional
            Outline stroke width in points (overridden by ``lw``).
        lw : float or None, optional
            Short alias for ``linewidth``.
        cycle : str, sequence of str, or Cycle, optional
            Custom color cycle applied across multi-series histograms.
        cycle_kw : dict of str to Any or None, optional
            Keyword arguments forwarded when building ``cycle``.
        colorbar : bool, str, or None, optional
            Optional colorbar directive forwarded to the axes guide helper.
        colorbar_kw : dict of str to Any or None, optional
            Keyword arguments forwarded to ``self.colorbar()``.
        legend : bool, str, or None, optional
            If truthy (or location string like ``'ur'``), attach a legend.
        legend_kw : dict of str to Any or None, optional
            Keyword arguments forwarded to ``self.legend()``.
        **extra_kwargs : Any
            Additional keyword arguments forwarded to the histogram backend.

        Returns
        -------
        Axes
            This axes for chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> rng = np.random.default_rng(42)
        >>> ctrl = rng.normal(0.0, 1.0, size=400)
        >>> treat = rng.normal(1.2, 1.15, size=400)
        >>> fig, ax = plt.subplots(refwidth=4.4, refheight=2.8)
        >>> ax.hist([ctrl, treat], bins=24, density=True, alpha=0.65, label=["Control", "Treated"])
        >>> ax.format(xlabel="Response score ($z$)", ylabel="Density ($p(z)$)")
        >>> ax.legend(loc="ur")
        >>> fig.save("hist_two_groups.svg")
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
        r"""Draw a horizontal 1D histogram (convenience wrapper for ``hist(..., orientation='horizontal')``).

        Parameters
        ----------
        x : 1D array-like, sequence of 1D arrays, 2D array, str, or None, optional
            Sample observations to bin along the vertical axis (or column name
            when ``data`` is passed).
        bins : int or None, optional
            Number of equal-width bins along y (auto-selected when ``None``).
        **kwargs : Any
            Additional keyword arguments forwarded to :meth:`hist` (such as
            ``density``, ``cumulative``, ``stacked``, ``color``, ``alpha``,
            ``label``, ``legend``).

        Returns
        -------
        Axes
            This axes for chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> rng = np.random.default_rng(18)
        >>> depths = rng.gamma(shape=3.5, scale=14.0, size=350)
        >>> fig, ax = plt.subplots(refwidth=3.6, refheight=3.4)
        >>> ax.histh(depths, bins=20, color="#0f766e", alpha=0.8)
        >>> ax.format(xlabel="Event count ($N$)", ylabel="Hypocenter depth ($z$, km)")
        >>> fig.save("histh_earthquake_depth.svg")
        """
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
        r"""Draw a box-and-whisker plot with quartile boxes, whiskers, and optional outliers.

        Summarizes one or more distributions via median, interquartile range
        (Q1-Q3), whiskers, optional flier points, and optional mean indicators,
        with full support for DataFrame ``data``/``hue``/``by`` grouping.

        Parameters
        ----------
        x : 1D/2D array-like, sequence of 1D arrays, mapping, str, or None, optional
            Distribution sample values (1D array, list of 1D arrays, 2D columns,
            dict of arrays, or DataFrame column name when ``data`` is given).
        positions : sequence of float or None, optional
            Center coordinates along the category axis for each box.
        widths : float or None, optional
            Box width in category-axis units (overridden by ``width`` when set).
        vert : bool, default True
            Draw vertical boxes when ``True`` or horizontal boxes when ``False``.
        width : float or None, optional
            Alias overriding ``widths`` for box width in category units.
        horizontal : bool or None, optional
            Explicit boolean orientation flag overriding ``vert`` when provided.
        showfliers : bool, default True
            Whether to plot outlier points beyond the whiskers.
        show_fliers : bool or None, optional
            Snake-case alias overriding ``showfliers`` when set.
        showmeans : bool, default False
            Whether to overlay group mean markers inside each box.
        show_means : bool or None, optional
            Snake-case alias overriding ``showmeans`` when set.
        means : bool, default False
            UltraPlot alias enabling mean markers (equivalent to ``showmeans``).
        mean : bool, default False
            Singular alias enabling mean markers.
        medians : bool, default False
            Reserved UltraPlot compatibility flag for median emphasis.
        median : bool, default False
            Singular alias for ``medians``.
        fill : bool or None, optional
            Whether to fill box interiors with color (``False`` draws hollow
            outlines).
        fillalpha : float or None, optional
            Alias overriding box interior opacity ``alpha`` when set.
        data : DataFrame or mapping of str to array-like, optional
            Tabular container from which ``x``, ``y``, ``hue``, and ``by``
            columns are extracted.
        y : str or array-like or None, optional
            Value column name or array when passing DataFrame ``data`` and
            category column ``x``.
        hue : str or array-like or None, optional
            Grouping variable producing dodged color-coded sub-boxes per
            category.
        by : str or array-like or None, optional
            Alias for ``hue`` specifying the categorical grouping variable.
        color : str, sequence of str, or Cycle, optional
            Fill color or per-box/per-group color palette.
        fillcolor : str, sequence of str, or None, optional
            Explicit box interior fill color(s) overriding ``color``.
        facecolor : str, sequence of str, or None, optional
            Matplotlib-compatible alias for ``fillcolor`` specifying fill color(s).
        fc : str, sequence of str, or None, optional
            Short alias for ``facecolor`` specifying box fill color(s).
        edgecolor : str or None, optional
            Stroke color for box borders, whiskers, and caps.
        alpha : float or sequence of float, default 0.8
            Box fill opacity in ``[0, 1]`` (scalar float or per-box sequence).
        label : str or None, optional
            Legend label for the boxplot series.
        labels : list of str or None, optional
            Category tick labels displayed along the category axis.
        zorder : int or None, optional
            Drawing order relative to other artists.
        hatch : str or sequence of str or None, optional
            Hatching pattern applied to box interiors.
        hatches : sequence of str or None, optional
            Per-box hatching sequence overriding ``hatch``.
        lw : float or None, optional
            Short alias for box outline stroke width in points.
        linewidth : float or None, optional
            Box outline stroke width in points.
        boxlw : float or None, optional
            Explicit stroke width in points specifically for box outlines.
        notch : bool, default False
            Matplotlib compatibility flag for notched median boxes.
        whis : float, tuple of (float, float), or None, optional
            Whisker reach specification (e.g. ``1.5`` IQR multiplier or
            percentile bounds).
        barstds : bool, float, or tuple, optional
            UltraPlot statistical summary flag for standard-deviation error bars.
        boxstds : bool, float, or tuple, optional
            UltraPlot statistical summary flag for standard-deviation boxes.
        shadestds : bool, float, or tuple, optional
            UltraPlot statistical summary flag for shaded standard-deviation bands.
        whiskerprops : mapping of str to Any or None, optional
            Style overrides (such as ``color``, ``linewidth``) for whiskers.
        boxprops : mapping of str to Any or None, optional
            Style overrides for the quartile box patches.
        medianprops : mapping of str to Any or None, optional
            Style overrides for the median indicator line.
        meanprops : mapping of str to Any or None, optional
            Style overrides for optional mean markers.
        cycle : str, sequence of str, or Cycle, optional
            Custom color cycle applied across boxes or ``hue`` groups.
        cycle_kw : dict of str to Any or None, optional
            Keyword arguments forwarded when constructing ``cycle``.
        **extra_kwargs : Any
            Additional keyword arguments forwarded to the boxplot renderer.

        Returns
        -------
        _ArtistList
            List-like handle container for the drawn boxplot series.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> rng = np.random.default_rng(3)
        >>> cohorts = [rng.normal(mu, sd, size=80) for mu, sd in [(5.2, 0.8), (6.4, 1.1), (5.9, 0.7)]]
        >>> fig, ax = plt.subplots(refwidth=4.2, refheight=2.8)
        >>> ax.boxplot(cohorts, labels=["Wild-type", "Mutant A", "Mutant B"], showmeans=True)
        >>> ax.format(ylabel="Expression ($\\log_2$ TPM)", title="Gene Expression Distribution")
        >>> fig.save("boxplot_expression.svg")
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
        r"""Draw a horizontal box-and-whisker plot (wrapper for ``boxplot(..., vert=False)``).

        Parameters
        ----------
        data : 1D/2D array-like, sequence of 1D arrays, DataFrame, or None, optional
            Sample distributions to plot horizontally, or a DataFrame when
            paired with ``x=``/``y=`` column names.
        *args : Any
            Additional positional arguments forwarded to :meth:`boxplot`.
        **kwargs : Any
            Keyword arguments forwarded to :meth:`boxplot` (such as ``labels``,
            ``positions``, ``showfliers``, ``showmeans``, ``hue``, ``color``).

        Returns
        -------
        _ArtistList
            List-like handle container for the drawn horizontal boxplot series.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> rng = np.random.default_rng(14)
        >>> samples = [rng.normal(22.0, 2.5, 60), rng.normal(28.5, 3.1, 60), rng.normal(25.0, 2.0, 60)]
        >>> fig, ax = plt.subplots(refwidth=4.4, refheight=2.6)
        >>> ax.boxh(samples, labels=["Batch 1", "Batch 2", "Batch 3"], showmeans=True)
        >>> ax.format(xlabel="Tensile strength ($\\sigma_u$, MPa)")
        >>> fig.save("boxh_tensile_strength.svg")
        """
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
        r"""Draw a KDE violin plot with optional half/split violins and inner quartile boxes.

        Estimates smooth kernel density envelopes for each distribution and
        overlays optional inner interquartile boxes, median ticks, and mean
        markers. Supports split opposing half-violins when grouping two ``hue``
        levels.

        Parameters
        ----------
        dataset : 1D/2D array-like, sequence of 1D arrays, mapping, or None, optional
            Sample distributions to plot (1D array, sequence of 1D arrays, 2D
            columns, or dict of arrays; optional when ``data`` is passed).
        positions : sequence of float or None, optional
            Center coordinates along the category axis for each violin.
        widths : float or None, optional
            Violin maximum width in category-axis units (overridden by
            ``width`` when set).
        vert : bool, default True
            Draw vertical violins when ``True`` or horizontal violins when
            ``False``.
        width : float or None, optional
            Explicit violin width overriding ``widths``.
        horizontal : bool or None, optional
            Explicit boolean orientation flag overriding ``vert`` when set.
        side : {'both', 'low', 'high'}, default 'both'
            Draw full symmetric violins (``'both'``) or half-violins on the
            lower or upper side of each axis position.
        split : bool, default False
            If ``True`` and ``hue`` has two levels, render the two groups as
            opposing halves of a shared violin.
        showmedians : bool, default True
            Whether to draw median markers inside each violin.
        show_median : bool or None, optional
            Snake-case alias overriding ``showmedians``.
        show_box : bool, default True
            Whether to render a slim inner interquartile box and whiskers
            inside each violin.
        means : bool, default False
            UltraPlot alias enabling mean markers inside each violin.
        mean : bool, default False
            Singular alias for ``means``.
        medians : bool or None, optional
            UltraPlot alias overriding ``showmedians`` when set.
        median : bool or None, optional
            Singular alias for ``medians``.
        barstds : bool, float, or tuple, optional
            UltraPlot summary flag for standard-deviation error bars.
        boxstds : bool, float, or tuple, optional
            UltraPlot summary flag for standard-deviation boxes.
        shadestds : bool, float, or tuple, optional
            UltraPlot summary flag for shaded standard-deviation bands.
        whiskerprops : mapping of str to Any or None, optional
            Style overrides for inner box whiskers.
        boxprops : mapping of str to Any or None, optional
            Style overrides for inner quartile boxes.
        medianprops : mapping of str to Any or None, optional
            Style overrides for median markers.
        meanprops : mapping of str to Any or None, optional
            Style overrides for mean markers.
        hatch : str or sequence of str or None, optional
            Hatching pattern applied to violin fills.
        hatches : sequence of str or None, optional
            Per-violin hatching sequence overriding ``hatch``.
        fillalpha : float or None, optional
            Alias overriding violin interior fill opacity ``alpha``.
        lw : float or None, optional
            Short alias for violin outline stroke width in points.
        linewidth : float or None, optional
            Violin outline stroke width in points.
        data : DataFrame or mapping of str to array-like, optional
            Tabular container from which ``x``, ``y``, ``hue``, and ``by``
            columns are resolved.
        x : str or array-like or None, optional
            Category column name or array when using ``data``.
        y : str or array-like or None, optional
            Value column name or array when using ``data``.
        hue : str or array-like or None, optional
            Grouping variable for dodged or ``split=True`` color-coded violins.
        by : str or array-like or None, optional
            Alias for ``hue`` specifying the grouping variable.
        color : str, sequence of str, or Cycle, optional
            Fill color or per-violin/per-group color palette.
        fillcolor : str, sequence of str, or None, optional
            Explicit fill color(s) overriding ``color``.
        facecolor : str, sequence of str, or None, optional
            Matplotlib-compatible alias for ``fillcolor`` specifying fill color(s).
        fc : str, sequence of str, or None, optional
            Short alias for ``facecolor`` specifying violin fill color(s).
        edgecolor : str or None, optional
            Stroke color for violin outlines and inner boxes.
        alpha : float or sequence of float, default 0.75
            Violin fill opacity in ``[0, 1]`` (scalar float or per-violin sequence).
        label : str or None, optional
            Legend label for the violin series.
        labels : list of str or None, optional
            Category tick labels along the category axis.
        zorder : int or None, optional
            Drawing order relative to other artists.
        cycle : str, sequence of str, or Cycle, optional
            Custom color cycle applied across violins or ``hue`` groups.
        cycle_kw : dict of str to Any or None, optional
            Keyword arguments forwarded when constructing ``cycle``.
        **extra_kwargs : Unpack[ViolinPlotExtraKwargs]
            Additional violin KDE and styling options.

        Returns
        -------
        _ArtistList
            List-like handle container for the drawn violin plot series.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> rng = np.random.default_rng(22)
        >>> g1 = rng.normal(4.0, 0.9, size=120)
        >>> g2 = np.concatenate([rng.normal(3.2, 0.5, 60), rng.normal(5.8, 0.6, 60)])
        >>> g3 = rng.normal(5.1, 1.0, size=120)
        >>> fig, ax = plt.subplots(refwidth=4.4, refheight=2.8)
        >>> ax.violinplot([g1, g2, g3], labels=["Control", "Bimodal", "Treated"], showmedians=True)
        >>> ax.format(ylabel="Cell diameter ($d$, um)", title="Morphology Distributions")
        >>> fig.save("violinplot_morphology.svg")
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
        r"""Draw a horizontal KDE violin plot (wrapper for ``violinplot(..., vert=False)``).

        Parameters
        ----------
        data : 1D/2D array-like, sequence of 1D arrays, DataFrame, or None, optional
            Sample distributions to plot horizontally, or a DataFrame when
            paired with ``x=``/``y=`` column names.
        *args : Any
            Additional positional arguments forwarded to :meth:`violinplot`.
        **kwargs : Any
            Keyword arguments forwarded to :meth:`violinplot` (such as
            ``labels``, ``side``, ``split``, ``showmedians``, ``color``).

        Returns
        -------
        _ArtistList
            List-like handle container for the drawn horizontal violin series.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> rng = np.random.default_rng(29)
        >>> groups = [rng.normal(62.0, 5.0, 90), rng.normal(71.0, 6.2, 90)]
        >>> fig, ax = plt.subplots(refwidth=4.4, refheight=2.6)
        >>> ax.violinh(groups, labels=["Site A", "Site B"], showmedians=True)
        >>> ax.format(xlabel="Soil moisture ($\\theta_v$, %)")
        >>> fig.save("violinh_soil_moisture.svg")
        """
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
        r"""Draw a raincloud plot combining half-KDE clouds, compact IQR boxes, and jittered rain.

        Displays distribution density, quartile summary, and raw individual
        observations simultaneously for each group in vertical or horizontal
        layout.

        Parameters
        ----------
        data : sequence of 1D arrays, 2D array, or mapping of str to array-like
            Sample distributions for each group (a dict's keys supply default
            category labels when ``labels`` is ``None``).
        labels : sequence of str or None, optional
            Tick labels along the category axis.
        horizontal : bool or None, optional
            If ``True``, orient rainclouds horizontally along x; defaults to
            vertical when both ``horizontal`` and ``orientation`` are omitted.
        orientation : {'v', 'h', 'vertical', 'horizontal'} or None, optional
            Explicit string orientation overriding ``horizontal`` when set.
        positions : sequence of float or None, optional
            Category-axis center coordinates for each group.
        colors : str, sequence of str, or Cycle, optional
            Per-group color palette for clouds, boxes, and rain points.
        width : float, default 0.38
            Peak height/width of each half-KDE cloud in category-axis units.
        box_width : float, default 0.10
            Thickness of the inner interquartile box in category-axis units.
        cloud_offset : float, default 0.07
            Gap offset placing the half-KDE cloud baseline next to the box.
        rain_offset : float, default 0.24
            Offset placing the jittered raw observation strip on the opposite
            side of the box.
        jitter : float, default 0.10
            Half-width of uniform random jitter applied to rain points.
        cloud_alpha : float or None, optional
            Fill opacity of the half-KDE cloud in ``[0, 1]`` (falls back to
            ``alpha`` or ``0.55``).
        rain_alpha : float, default 0.72
            Opacity of the jittered rain scatter points in ``[0, 1]``.
        box_alpha : float, default 0.92
            Fill opacity of the compact IQR boxes in ``[0, 1]``.
        alpha : float or None, optional
            Convenience opacity override for ``cloud_alpha`` when set.
        marker_size : float or None, optional
            Marker area in points squared for rain points (falls back to
            ``point_size`` or ``14.0``).
        point_size : float or None, optional
            Alias for ``marker_size`` in points squared.
        show_cloud : bool, default True
            Whether to draw the translucent half-KDE density cloud.
        show_box : bool, default True
            Whether to draw the compact IQR boxplot with whiskers and median.
        show_rain : bool or None, optional
            Whether to draw the jittered raw observation points (falls back to
            ``show_points`` or ``True``).
        show_points : bool or None, optional
            Alias for ``show_rain``.
        show_means : bool, default False
            Whether to overlay group mean markers on each box.
        kde_points : int or None, optional
            Number of evaluation grid points per Gaussian KDE cloud (falls back
            to ``gridsize`` or ``128``).
        gridsize : int or None, optional
            Alias for ``kde_points``.
        seed : int, default 0
            Random seed for reproducible rain-point jitter.
        edgecolor : str or None, optional
            Outline color for KDE clouds, box borders, and whiskers.
        edgewidth : float, default 1.0
            Outline stroke width in points.

        Returns
        -------
        Axes
            This axes for chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> rng = np.random.default_rng(7)
        >>> scores = {
        ...     "Placebo": rng.normal(54.0, 7.5, size=75),
        ...     "Low Dose": rng.normal(63.0, 8.0, size=75),
        ...     "High Dose": rng.normal(71.5, 6.8, size=75),
        ... }
        >>> fig, ax = plt.subplots(refwidth=4.4, refheight=2.8)
        >>> ax.raincloud(scores, show_means=True, seed=7)
        >>> ax.format(ylabel="Biomarker score ($S$)", title="Dose-Group Raincloud")
        >>> fig.save("ax_raincloud_biomarker.svg")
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
        r"""Draw a classic or layered multi-stage Sankey flow diagram on this axes.

        Delegates to :func:`plotato.extra_plots.sankey`, supporting both
        classic signed 1D single-junction flows and multi-stage DAG
        ``(source, target, value)`` flow networks.

        Parameters
        ----------
        flows : 1D array-like, sequence of tuples/dicts, or mapping, optional
            Signed 1D flow magnitudes (classic mode) or directed flow links
            ``(source, target, value)`` / dicts / ``{(source, target): value}``
            (layered multi-stage mode).
        **kwargs : Any
            Additional options forwarded to :func:`plotato.extra_plots.sankey`,
            including ``nodes``, ``links``, ``layers``, ``style``, ``colors``,
            ``align``, ``flow_alpha``, ``show_values``, and classic mode
            options.

        Returns
        -------
        SankeyDiagram or ClassicSankeyDiagram
            Structured diagram handle exposing rendered nodes, flows, labels,
            and layout coordinates.

        Examples
        --------
        >>> import plotato as plt
        >>> edges = [
        ...     ("Coal", "Power", 30.0), ("Gas", "Power", 45.0), ("Wind", "Power", 25.0),
        ...     ("Power", "Industry", 52.0), ("Power", "Homes", 36.0), ("Power", "Loss", 12.0),
        ... ]
        >>> fig, ax = plt.subplots(refwidth=4.8, refheight=2.8)
        >>> ax.sankey(edges, style="budget", show_values=True)
        >>> ax.format(title="Power Flow Diagram (GW)")
        >>> fig.save("ax_sankey_power.svg")
        """
        from . import extra_plots as _extra_plots

        return _extra_plots.sankey(self, flows, **kwargs)

    def treemap(self, values: Any, **kwargs: Any) -> Axes:
        r"""Draw a flat or hierarchical squarified treemap partitioning area by ``values``.

        Delegates to :func:`plotato.extra_plots.treemap` using the
        Bruls-Huizing-van Wijk squarified layout with auto-fitted labels.

        Parameters
        ----------
        values : sequence of float, ndarray, or mapping (flat or nested)
            Positive tile weights as a 1D sequence, a flat ``dict[str, float]``,
            or a nested mapping for hierarchical treemaps.
        **kwargs : Any
            Additional options forwarded to :func:`plotato.extra_plots.treemap`,
            including ``labels``, ``colors``, ``cmap``, ``pad``, ``alpha``,
            ``show_values``, and ``fmt``.

        Returns
        -------
        Axes
            This axes for chaining.

        Examples
        --------
        >>> import plotato as plt
        >>> storage = {"Genomics": 420.0, "Imaging": 310.0, "Simulations": 260.0, "Logs": 95.0}
        >>> fig, ax = plt.subplots(refwidth=4.4, refheight=2.8)
        >>> ax.treemap(storage, show_values=True, fmt="{:.0f} TB", pad=0.02)
        >>> ax.format(title="Research Cluster Storage Allocation")
        >>> fig.save("ax_treemap_storage.svg")
        """
        from . import extra_plots as _extra_plots

        return _extra_plots.treemap(self, values, **kwargs)

    def ribbon(self, matrix_or_dict: Any, **kwargs: Any) -> Axes:
        r"""Draw smooth cubic-Bezier ranked ribbons or bipartite/alluvial flow bands.

        Convenience method delegating to :func:`plotato.extra_plots.ribbon`.

        Parameters
        ----------
        matrix_or_dict : 2D array-like, mapping, sequence of records, or DataFrame
            Stage-share matrix ``(n_categories, n_steps)``, dict of stage
            sequences, bipartite transition matrix/flows, or long-form alluvial
            table.
        **kwargs : Any
            Additional options forwarded to :func:`plotato.extra_plots.ribbon`,
            including ``x``, ``labels``, ``colors``, ``alpha``, ``gap``,
            ``transition``, ``period_col``, and ``topic_col``.

        Returns
        -------
        Axes
            This axes for chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> shares = {"Python": [28, 36, 44, 51], "Rust": [6, 12, 20, 27], "C++": [42, 34, 24, 15], "Other": [24, 18, 12, 7]}
        >>> years = np.array([2020, 2022, 2024, 2026], dtype=float)
        >>> fig, ax = plt.subplots(refwidth=4.6, refheight=2.8)
        >>> ax.ribbon(shares, x=years, alpha=0.78)
        >>> ax.format(xlabel="Year ($t$)", title="Language Share Evolution")
        >>> fig.save("ax_ribbon_languages.svg")
        """
        from . import extra_plots as _extra_plots

        return _extra_plots.ribbon(self, matrix_or_dict, **kwargs)

    def hist2d(self, x: Any, y: Any, bins: Any = 25, **kwargs: Any) -> Mappable:
        r"""Draw a 2D bivariate histogram using ``numpy.histogram2d`` and ``pcolormesh``.

        Convenience method delegating to :func:`plotato.plot_types.hist2d`.

        Parameters
        ----------
        x : 1D array-like
            Sample x-coordinates (flattened internally; non-finite pairs are
            dropped).
        y : 1D array-like
            Sample y-coordinates matching the length of ``x``.
        bins : int, tuple of (int, int), or sequence of array-like, default 25
            Bin count(s) or explicit ``[xedges, yedges]`` arrays forwarded to
            ``numpy.histogram2d``.
        **kwargs : Any
            Additional options forwarded to :func:`plotato.plot_types.hist2d`,
            including ``range``, ``cmap``, ``density``, ``norm``, ``colorbar``,
            and ``colorbar_kw``.

        Returns
        -------
        Mappable
            Color-mapping handle for the rendered 2D histogram mesh.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> rng = np.random.default_rng(16)
        >>> x = rng.normal(0.0, 1.2, size=1800)
        >>> y = -0.55 * x + rng.normal(0.0, 0.85, size=1800)
        >>> fig, ax = plt.subplots(refwidth=3.8, refheight=3.2)
        >>> ax.hist2d(x, y, bins=(28, 28), cmap="inferno", colorbar="r")
        >>> ax.format(xlabel="Velocity ($v_x$, m/s)", ylabel="Velocity ($v_y$, m/s)")
        >>> fig.save("ax_hist2d_velocity.svg")
        """
        return _plot_types.hist2d(self, x, y, bins=bins, **kwargs)

    def kde(self, data: Any, **kwargs: Any) -> Axes:
        r"""Draw a 1D Gaussian kernel density estimate curve with optional shading and rug.

        Convenience method delegating to :func:`plotato.plot_types.kde`.

        Parameters
        ----------
        data : array-like
            1D (or flattenable) numeric sample values; non-finite entries are
            ignored before KDE evaluation.
        **kwargs : Any
            Additional options forwarded to :func:`plotato.plot_types.kde`,
            including ``gridsize``, ``bandwidth``, ``color``, ``linewidth``,
            ``fill``, ``alpha``, ``label``, ``horizontal``, and ``rug``.

        Returns
        -------
        Axes
            This axes for chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> rng = np.random.default_rng(33)
        >>> lifetimes = rng.gamma(shape=4.2, scale=2.5, size=300)
        >>> fig, ax = plt.subplots(refwidth=4.2, refheight=2.6)
        >>> ax.kde(lifetimes, color="#1d4ed8", fill=True, rug=True, label="Decay")
        >>> ax.format(xlabel="Lifetime ($\\tau$, ns)", ylabel="Density ($p(\\tau)$)")
        >>> ax.legend(loc="ur")
        >>> fig.save("ax_kde_lifetime.svg")
        """
        return _plot_types.kde(self, data, **kwargs)

    def radar(
        self, values: Any, labels: Sequence[str] | None = None, **kwargs: Any
    ) -> Axes:
        r"""Draw a multi-variable radar (spider) chart with closed polygonal or circular rings.

        Delegates to :func:`plotato.extra_plots.radar` for rendering one or
        more multivariate profiles across shared radial spokes.

        Parameters
        ----------
        values : 1D array-like, 2D array-like, or mapping of str to sequence of float
            Metric scores across at least 3 variables (1D vector, 2D array of
            shape ``(n_series, M)``, or dict ``{series_name: scores}``).
        labels : sequence of str or None, optional
            Axis spoke labels displayed around the perimeter.
        **kwargs : Any
            Additional options forwarded to :func:`plotato.extra_plots.radar`,
            including ``series_labels``, ``colors``, ``alpha``, ``fill``,
            ``vmax``, ``r_lim``, ``circular``, ``n_rings``, and ``legend``.

        Returns
        -------
        Axes
            This axes for chaining.

        Examples
        --------
        >>> import plotato as plt
        >>> dims = ["Speed", "Accuracy", "Memory", "Stability", "Portability"]
        >>> scores = {"Engine v1": [0.72, 0.85, 0.68, 0.80, 0.75], "Engine v2": [0.94, 0.91, 0.88, 0.90, 0.93]}
        >>> fig, ax = plt.subplots(refwidth=3.8, refheight=3.8)
        >>> ax.radar(scores, labels=dims, vmax=1.0, legend="ur")
        >>> ax.format(title="Renderer Release Comparison")
        >>> fig.save("ax_radar_renderer.svg")
        """
        from . import extra_plots as _extra_plots

        return _extra_plots.radar(self, values, labels=labels, **kwargs)

    radar_chart = radar

    spider = radar

    def parallel_coords(
        self, data: Any, columns: Sequence[str] | None = None, **kwargs: Any
    ) -> Axes:
        r"""Draw a parallel coordinates plot across multidimensional numeric features.

        Delegates to :func:`plotato.extra_plots.parallel_coords`, mapping each
        feature column onto an evenly spaced vertical axis with optional
        per-column normalization and group coloring.

        Parameters
        ----------
        data : 2D array-like, mapping of str to array-like, or DataFrame
            Multivariate observations of shape ``(n_samples, n_features)`` (at
            least 2 numeric columns), a dict of 1D arrays, or a DataFrame.
        columns : sequence of str or None, optional
            Ordered feature labels for each vertical parallel axis.
        **kwargs : Any
            Additional options forwarded to
            :func:`plotato.extra_plots.parallel_coords`, including ``groups``,
            ``hue``, ``class_column``, ``normalize``, ``curved``, ``colors``,
            ``alpha``, ``linewidth``, and ``legend``.

        Returns
        -------
        Axes
            This axes for chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> rng = np.random.default_rng(41)
        >>> mat = np.column_stack([
        ...     rng.normal(5.0, 1.0, 30), rng.normal(3.0, 0.6, 30),
        ...     rng.normal(2.2, 0.8, 30), rng.normal(0.9, 0.3, 30),
        ... ])
        >>> labels = np.repeat(["Class A", "Class B"], 15)
        >>> fig, ax = plt.subplots(refwidth=4.6, refheight=2.8)
        >>> ax.parallel_coords(mat, columns=["Sepal L", "Sepal W", "Petal L", "Petal W"], groups=labels, legend="ur")
        >>> ax.format(title="Multivariate Morphology")
        >>> fig.save("ax_parallel_coords.svg")
        """
        from . import extra_plots as _extra_plots

        return _extra_plots.parallel_coords(self, data, columns=columns, **kwargs)

    parallel_coordinates = parallel_coords

    def beeswarm(self, *args: Any, **kwargs: Any) -> Axes:
        r"""Draw a non-overlapping categorical or SHAP-style feature-colored beeswarm plot.

        Delegates to :func:`plotato.extra_plots.beeswarm` using deterministic
        Clarke-Eklund swarm packing so individual observations never overlap.

        Parameters
        ----------
        *args : Any
            Positional arguments forwarded to
            :func:`plotato.extra_plots.beeswarm` (typically ``dataset`` as a
            sequence of 1D arrays, 2D array, mapping, or DataFrame, plus
            optional ``positions`` and ``labels``).
        **kwargs : Any
            Additional keyword arguments forwarded to
            :func:`plotato.extra_plots.beeswarm`, including ``labels``,
            ``colors``, ``s``, ``width``, ``alpha``, ``orientation``,
            ``feature_values``, ``cmap``, ``colorbar``, and ``zero_line``.

        Returns
        -------
        Axes or Mappable
            Returns ``self`` (or a :class:`~plotato.axes.Mappable` in
            feature-colormapped SHAP mode).

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> rng = np.random.default_rng(25)
        >>> g1 = rng.normal(10.0, 1.4, size=40)
        >>> g2 = rng.normal(13.2, 1.8, size=40)
        >>> g3 = rng.normal(15.6, 1.5, size=40)
        >>> fig, ax = plt.subplots(refwidth=4.4, refheight=2.8)
        >>> ax.beeswarm([g1, g2, g3], labels=["Ctrl", "Low", "High"], s=22.0)
        >>> ax.format(ylabel="Response ($R$, mV)", title="Treatment Beeswarm")
        >>> fig.save("ax_beeswarm_treatment.svg")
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
        r"""Draw a differential-expression volcano plot (``log2fc`` vs ``-log10(pvalues)``).

        Classifies features into up-regulated, down-regulated, and
        non-significant populations using ``fc_thresh`` and ``p_thresh``, draws
        optional threshold guidelines, and annotates the top significant hits.

        Parameters
        ----------
        log2fc : 1D array-like
            Log2 fold-change values for each feature/gene (length ``N``).
        pvalues : 1D array-like
            Raw or adjusted statistical p-values in ``(0, 1]`` matching
            ``log2fc`` (plotted as ``-log10(p)`` along the y-axis).
        labels : sequence of str or None, optional
            Optional gene/feature names of length ``N`` used to label the top
            ``top_n_labels`` significant points.
        fc_thresh : float, default 1.0
            Absolute log2 fold-change cutoff separating significant up/down
            features from background.
        p_thresh : float, default 0.05
            Statistical p-value threshold separating significant hits from
            non-significant points.
        top_n_labels : int, default 10
            Maximum number of top significant hits to annotate with text labels
            when ``labels`` is supplied.
        up_color : str or None, optional
            Marker color for significantly up-regulated features (``log2fc >= fc_thresh``
            and ``p <= p_thresh``).
        down_color : str or None, optional
            Marker color for significantly down-regulated features (``log2fc <= -fc_thresh``
            and ``p <= p_thresh``).
        ns_color : str or None, optional
            Marker color for non-significant background features.
        marker_size : float, default 22.0
            Marker area in points squared for significant up/down points.
        ns_marker_size : float, default 14.0
            Marker area in points squared for non-significant points.
        alpha : float, default 0.88
            Opacity of significant points in ``[0, 1]``.
        ns_alpha : float, default 0.50
            Opacity of non-significant background points in ``[0, 1]``.
        show_thresholds : bool, default True
            Whether to draw dashed vertical ``+/- fc_thresh`` and horizontal
            ``-log10(p_thresh)`` cutoff lines.
        label_fontsize : float, default 7.5
            Font size in points for annotated hit labels.
        up_label : str, default 'Up'
            Legend label for the up-regulated group.
        down_label : str, default 'Down'
            Legend label for the down-regulated group.
        ns_label : str, default 'NS'
            Legend label for the non-significant group.
        legend : bool, str, or None, optional
            If truthy (or location string like ``'ur'``), attach a legend.
        legend_kw : dict of str to Any or None, optional
            Keyword arguments forwarded to ``self.legend()``.

        Returns
        -------
        Axes
            This axes for chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> rng = np.random.default_rng(42)
        >>> n = 220
        >>> log2fc = rng.normal(0.0, 1.3, size=n)
        >>> pvals = np.clip(10.0 ** (-np.abs(log2fc) * rng.uniform(0.6, 2.2, size=n)), 1e-12, 1.0)
        >>> genes = [f"GENE{i:03d}" for i in range(n)]
        >>> fig, ax = plt.subplots(refwidth=4.4, refheight=3.2)
        >>> ax.volcano(log2fc, pvals, labels=genes, fc_thresh=1.0, p_thresh=0.05, top_n_labels=6, legend="ur")
        >>> ax.format(xlabel="Log2 fold change ($\\log_2 \\mathrm{FC}$)", ylabel="Significance ($-\\log_{10} p$)")
        >>> fig.save("ax_volcano_rnaseq.svg")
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
        r"""Draw a meta-analysis / effect-size forest plot with CI whiskers and weight-scaled squares.

        Plots study point estimates with horizontal confidence interval whiskers,
        a vertical null-effect reference line, optional right-margin numeric
        ``estimate [ci_low, ci_high]`` annotations, and an optional
        inverse-variance pooled summary diamond.

        Parameters
        ----------
        labels : sequence of str
            Ordered study, subgroup, or model names listed along the y-axis
            (length ``N``).
        estimates : 1D array-like
            Point effect estimates for each row (length ``N``).
        ci_low : 1D array-like
            Lower confidence interval bounds for each row (length ``N``).
        ci_high : 1D array-like
            Upper confidence interval bounds for each row (length ``N``).
        weights : 1D array-like or None, optional
            Optional positive study weights scaling square marker areas between
            ``min_marker_size`` and ``max_marker_size``.
        is_summary : sequence of bool or None, optional
            Boolean mask marking specific rows as summary diamonds rather than
            individual study squares.
        null_value : float, default 0.0
            Vertical no-effect reference value (e.g. ``0.0`` for mean
            differences or log-odds; ``1.0`` for hazard/odds ratios).
        show_null_line : bool, default True
            Whether to draw the dashed vertical line at ``null_value``.
        show_ci_text : bool, default True
            Whether to annotate numeric ``est [lo, hi]`` text to the right of
            each whisker.
        decimals : int, default 2
            Number of decimal places formatted in right-side CI annotations.
        show_pooled : bool, default False
            If ``True``, compute and append an inverse-variance pooled summary
            row rendered as a diamond.
        pooled_label : str, default 'Overall'
            Row label for the pooled summary diamond when ``show_pooled=True``.
        pooled_override : tuple of (float, float, float) or None, optional
            Optional explicit ``(est, ci_low, ci_high)`` tuple overriding the
            automatic inverse-variance pooled calculation.
        color : str or None, optional
            Fill and whisker color for individual study rows.
        summary_color : str or None, optional
            Fill and stroke color string for summary diamond rows in the forest plot.
        min_marker_size : float, default 24.0
            Minimum square marker area in points squared when scaling by
            ``weights``.
        max_marker_size : float, default 120.0
            Maximum square marker area in points squared when scaling by
            ``weights``.
        whisker_linewidth : float, default 1.3
            Stroke width in points for confidence-interval whiskers.
        capsize : float, default 3.0
            Half-height in points of vertical whisker end caps.
        fontsize : float, default 8.0
            Font size in points for study labels and CI text annotations.
        xlabel : str or None, optional
            Optional horizontal axis label (e.g. ``'Hazard ratio (HR)'``).

        Returns
        -------
        Axes
            This axes for chaining.

        Examples
        --------
        >>> import plotato as plt
        >>> studies = ["Trial 2019", "Trial 2020", "Trial 2021", "Trial 2023", "Trial 2024"]
        >>> est = [0.35, 0.52, 0.28, 0.64, 0.48]
        >>> lo = [0.08, 0.24, -0.04, 0.36, 0.22]
        >>> hi = [0.62, 0.80, 0.60, 0.92, 0.74]
        >>> weights = [18.0, 24.0, 14.0, 26.0, 22.0]
        >>> fig, ax = plt.subplots(refwidth=4.8, refheight=3.0)
        >>> ax.forest(studies, est, lo, hi, weights=weights, show_pooled=True, xlabel="Effect size ($d$)")
        >>> ax.format(title="Meta-Analysis Forest Plot")
        >>> fig.save("ax_forest_meta.svg")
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
        r"""Draw a Normal Q-Q plot with reference line and pointwise confidence envelope.

        Plots empirical order statistics of ``samples`` against theoretical
        standard Normal quantiles ``z`` to diagnose skewness, kurtosis, and
        heavy tails.

        Parameters
        ----------
        samples : 1D array-like
            Empirical sample observations (flattened internally; non-finite
            values are ignored).
        quartile_line : bool, default True
            If ``True``, fit the reference line through the empirical/theoretical
            first and third quartiles (Q1, Q3); if ``False``, fit via ordinary
            least squares.
        show_ci : bool, default True
            Whether to shade the pointwise Normal order-statistic confidence
            envelope around the reference line.
        ci_level : float, default 0.95
            Two-sided confidence level in ``(0, 1)`` for the shaded envelope.
        point_color : str or None, optional
            Scatter marker color for empirical quantile points.
        line_color : str or None, optional
            Stroke color for the reference quantile line.
        band_color : str or None, optional
            Fill color for the confidence envelope polygon.
        marker_size : float, default 20.0
            Marker area in points squared for quantile scatter points.
        linewidth : float, default 1.4
            Stroke width in points for the reference line.
        alpha : float, default 0.82
            Opacity of the quantile scatter markers in ``[0, 1]``.
        band_alpha : float, default 0.18
            Opacity of the shaded confidence band in ``[0, 1]``.
        legend : bool, str, or None, optional
            If truthy (or location string like ``'ul'``), attach a legend.
        legend_kw : dict of str to Any or None, optional
            Keyword arguments forwarded to ``self.legend()``.

        Returns
        -------
        Axes
            This axes for chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> rng = np.random.default_rng(31)
        >>> residuals = rng.standard_t(df=8, size=140)
        >>> fig, ax = plt.subplots(refwidth=4.0, refheight=3.2)
        >>> ax.qqplot(residuals, quartile_line=True, show_ci=True, ci_level=0.95, legend="ul")
        >>> ax.format(xlabel="Theoretical quantile ($z$)", ylabel="Sample quantile ($q$)")
        >>> fig.save("ax_qqplot_residuals.svg")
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
        r"""Draw a Bland-Altman method-agreement plot (``(m1 + m2) / 2`` vs ``m1 - m2``).

        Evaluates systematic bias and limits of agreement (``bias +/- loa_sd * SD``)
        between paired measurements from two instruments, assays, or raters.

        Parameters
        ----------
        m1 : 1D array-like
            First set of paired measurements (length ``N``; non-finite pairs
            are dropped jointly with ``m2``).
        m2 : 1D array-like
            Second set of paired measurements matching the length of ``m1``.
        loa_sd : float, default 1.96
            Standard-deviation multiplier defining the upper and lower limits
            of agreement (``1.96`` corresponds to ~95% limits).
        show_band : bool, default True
            Whether to shade the horizontal band between the lower and upper
            limits of agreement.
        show_annotations : bool, default True
            Whether to annotate numeric bias and upper/lower LoA values beside
            their horizontal guide lines.
        decimals : int, default 2
            Number of decimal places formatted in bias/LoA text annotations.
        point_color : str or None, optional
            Marker color for paired difference scatter points.
        mean_color : str or None, optional
            Stroke color for the horizontal mean-bias line.
        loa_color : str or None, optional
            Stroke color for the upper and lower limits-of-agreement lines.
        band_color : str or None, optional
            Fill color for the shaded limits-of-agreement band.
        marker_size : float, default 24.0
            Marker area in points squared for scatter points.
        alpha : float, default 0.80
            Opacity of scatter markers in ``[0, 1]``.
        band_alpha : float, default 0.10
            Opacity of the shaded LoA band in ``[0, 1]``.
        fontsize : float, default 7.8
            Font size in points for bias/LoA labels.
        legend : bool, str, or None, optional
            If truthy (or location string like ``'ur'``), attach a legend.
        legend_kw : dict of str to Any or None, optional
            Keyword arguments forwarded to ``self.legend()``.

        Returns
        -------
        Axes
            This axes for chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> rng = np.random.default_rng(19)
        >>> reference = rng.uniform(80.0, 160.0, size=70)
        >>> sensor_a = reference + rng.normal(0.0, 3.2, size=70)
        >>> sensor_b = reference + 2.1 + rng.normal(0.0, 3.6, size=70)
        >>> fig, ax = plt.subplots(refwidth=4.4, refheight=3.0)
        >>> ax.bland_altman(sensor_a, sensor_b, loa_sd=1.96, show_band=True)
        >>> ax.format(xlabel="Pair mean ($\\bar{x}$, mmHg)", ylabel="Difference ($\\Delta x$, mmHg)")
        >>> fig.save("ax_bland_altman_bp.svg")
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
        r"""Draw a stacked overlapping KDE or histogram ridgeline ("joy") plot.

        Renders multiple 1D distributions offset vertically with controllable
        overlap, optional median tick markers, per-ridge or colormap coloring,
        and delegation to :func:`plotato.extra_plots.ridgeline` for histogram
        or advanced positioning options.

        Parameters
        ----------
        data : sequence of 1D arrays, 2D array, mapping, or DataFrame
            Group sample distributions to stack vertically (mapping keys supply
            default ridge labels when ``labels`` is ``None``).
        labels : sequence of str or None, optional
            Tick labels along the vertical ridge axis.
        overlap : float, default 1.5
            Peak amplitude scaling relative to ``baseline_step`` (values above
            ``1.0`` overlap adjacent ridges).
        bandwidth : float or None, optional
            Explicit Gaussian KDE bandwidth in data units (takes precedence
            over ``bw``).
        bw : float or None, optional
            Short alias for ``bandwidth``.
        show_medians : bool, default False
            If ``True``, draw vertical median tick lines inside each density
            ridge.
        cmap : str or Colormap or None, optional
            Colormap mapping ridge index/position to fill colors.
        colors : str, sequence of str, or Cycle, optional
            Explicit per-ridge fill colors when ``cmap`` is ``None``.
        facecolor : str, sequence of str, or None, optional
            Explicit ridge fill color(s) overriding ``colors``.
        fc : str, sequence of str, or None, optional
            Short alias for ``facecolor`` specifying ridge fill color(s).
        color : str, sequence of str, or None, optional
            Fallback fill color(s) when ``colors`` and ``facecolor`` are omitted.
        alpha : float, default 0.85
            Fill opacity of ridge polygons in ``[0, 1]``.
        edgecolor : str, sequence of str, or None, optional
            Outline stroke color along each ridge curve (overridden by ``ec``).
        ec : str, sequence of str, or None, optional
            Short alias for ``edgecolor`` specifying ridge outline color(s).
        linewidth : float, default 1.1
            Outline stroke width in points (overridden by ``lw``).
        lw : float or None, optional
            Short alias for ``linewidth``.
        kde_points : int, default 160
            Number of evaluation points per Gaussian KDE curve.
        points : int or None, optional
            Alias overriding ``kde_points`` when set.
        normalize_each : bool, default True
            If ``True``, normalize each ridge independently to peak height ``1``
            before scaling by ``overlap``; if ``False``, share a common density
            scale across ridges.
        baseline_step : float, default 1.0
            Vertical spacing in y-axis units between consecutive ridge
            baselines.
        positions : sequence of float or None, optional
            Optional explicit continuous vertical baseline coordinates for each
            ridge.
        **kwargs : Any
            Additional keyword arguments forwarded to
            :func:`plotato.extra_plots.ridgeline` (such as ``hist=True``,
            ``bins``, ``colorbar``, ``height``).

        Returns
        -------
        list of Any
            Handles/metadata entries for the rendered ridge curves.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> rng = np.random.default_rng(11)
        >>> cohorts = {f"20{y}": rng.normal(14.0 + 0.6 * idx, 2.2, size=150) for idx, y in enumerate([20, 22, 24, 26])}
        >>> fig, ax = plt.subplots(refwidth=4.4, refheight=3.2)
        >>> ax.ridgeline(cohorts, overlap=1.6, cmap="viridis", show_medians=True)
        >>> ax.format(xlabel="Annual anomaly ($\\Delta T$, K)", title="Decadal Shift")
        >>> fig.save("ax_ridgeline_shift.svg")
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
        r"""Draw a horizontal overlapping KDE or histogram ridgeline plot.

        Convenience method delegating to :func:`plotato.extra_plots.ridgelineh`.

        Parameters
        ----------
        dataset : sequence of 1D arrays, 2D array, mapping, or DataFrame
            Group sample distributions to stack horizontally along x.
        **kwargs : Any
            Additional options forwarded to
            :func:`plotato.extra_plots.ridgelineh`, including ``labels``,
            ``overlap``, ``colors``, ``cmap``, ``alpha``, ``hist``, and ``bw``.

        Returns
        -------
        list of Any
            List of rendered horizontal ridge artist handles.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> rng = np.random.default_rng(24)
        >>> strata = {f"S{i}": rng.normal(10.0 + 1.8 * i, 1.3, size=120) for i in range(4)}
        >>> fig, ax = plt.subplots(refwidth=4.4, refheight=3.0)
        >>> ax.ridgelineh(strata, overlap=0.5, cmap="magma")
        >>> ax.format(ylabel="Porosity ($\\phi$, %)", title="Core Strata Profiles")
        >>> fig.save("ax_ridgelineh_porosity.svg")
        """
        from . import extra_plots as _extra_plots

        return _extra_plots.ridgelineh(self, dataset, **kwargs)

    def bxp(self, bxpstats: Any, **kwargs: Any) -> Axes:
        r"""Draw box-and-whisker plots directly from precomputed summary statistics dicts.

        Convenience method delegating to :func:`plotato.extra_plots.bxp`.

        Parameters
        ----------
        bxpstats : sequence of mapping of str to Any
            Sequence of summary-statistic dicts containing ``'med'``, ``'q1'``,
            ``'q3'``, ``'whislo'``, and ``'whishi'`` (plus optional ``'fliers'``
            and ``'label'``).
        **kwargs : Any
            Additional options forwarded to :func:`plotato.extra_plots.bxp`,
            including ``positions``, ``vert``, ``widths``, ``color``, and
            ``showfliers``.

        Returns
        -------
        Axes
            This axes for chaining.

        Examples
        --------
        >>> import plotato as plt
        >>> stats = [
        ...     {"label": "Run A", "whislo": 1.4, "q1": 2.1, "med": 2.8, "q3": 3.5, "whishi": 4.4, "fliers": [5.1]},
        ...     {"label": "Run B", "whislo": 1.9, "q1": 2.6, "med": 3.3, "q3": 4.0, "whishi": 4.9, "fliers": []},
        ... ]
        >>> fig, ax = plt.subplots(refwidth=3.8, refheight=2.8)
        >>> ax.bxp(stats, widths=0.5, showfliers=True)
        >>> ax.format(ylabel="Error norm ($\\|r\\|_2$)", title="Precomputed Summary Boxes")
        >>> fig.save("ax_bxp_summary.svg")
        """
        from . import extra_plots as _extra_plots

        return _extra_plots.bxp(self, bxpstats, **kwargs)

    def chord(self, matrix: Any, **kwargs: Any) -> Axes:
        r"""Draw a circular chord diagram showing weighted flows between nodes.

        Convenience method delegating to :func:`plotato.extra_plots.chord`.

        Parameters
        ----------
        matrix : 2D square array-like or DataFrame
            Square ``(N, N)`` matrix of non-negative pairwise flow magnitudes
            from row ``i`` to column ``j``.
        **kwargs : Any
            Additional options forwarded to :func:`plotato.extra_plots.chord`,
            including ``labels``, ``colors``, ``gap_deg``, ``alpha``,
            ``radius``, ``inner_radius``, ``fontsize``, and ``start_angle_deg``.

        Returns
        -------
        Axes
            This axes for chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> mat = np.array([
        ...     [0.0, 12.0, 7.0, 4.0],
        ...     [9.0, 0.0, 15.0, 6.0],
        ...     [5.0, 11.0, 0.0, 10.0],
        ...     [3.0, 8.0, 13.0, 0.0],
        ... ])
        >>> fig, ax = plt.subplots(refwidth=3.8, refheight=3.8)
        >>> ax.chord(mat, labels=["EU", "US", "APAC", "LATAM"], gap_deg=2.5, alpha=0.56)
        >>> ax.format(title="Trade Flow Matrix")
        >>> fig.save("ax_chord_trade.svg")
        """
        from . import extra_plots as _extra_plots

        return _extra_plots.chord(self, matrix, **kwargs)

    chord_diagram = chord

    def graph(self, edges_or_adj: Any, **kwargs: Any) -> Axes:
        r"""Draw a network graph with spring, circular, grid, or spectral layout.

        Convenience method delegating to :func:`plotato.extra_plots.graph`.

        Parameters
        ----------
        edges_or_adj : sequence of edges, 2D ndarray, or NetworkX-like graph
            Graph input as an edge list ``[(u, v[, w]), ...]``, a square
            ``(N, N)`` adjacency matrix, or a duck-typed NetworkX graph.
        **kwargs : Any
            Additional options forwarded to :func:`plotato.extra_plots.graph`,
            including ``nodes``, ``pos``, ``layout``, ``node_color``,
            ``node_size``, ``edge_color``, ``directed``, ``labels``, ``seed``.

        Returns
        -------
        tuple of (_GraphOffsetProxy, _GraphOffsetProxy, dict or bool)
            Node offsets, edge midpoints, and label handle map returned by
            :func:`plotato.extra_plots.graph`.

        Examples
        --------
        >>> import plotato as plt
        >>> edges = [("A", "B"), ("B", "C"), ("C", "D"), ("D", "A"), ("A", "C"), ("B", "E")]
        >>> fig, ax = plt.subplots(refwidth=4.0, refheight=3.4)
        >>> ax.graph(edges, layout="spring", labels=True, node_color="#0f766e", seed=8)
        >>> ax.format(title="Interaction Network")
        >>> fig.save("ax_graph_network.svg")
        """
        from . import extra_plots as _extra_plots

        return _extra_plots.graph(self, edges_or_adj, **kwargs)

    def phylogeny(self, tree: Any, **kwargs: Any) -> Axes:
        r"""Draw a rectangular or circular phylogenetic tree from Newick, dict, or linkage data.

        Convenience method delegating to :func:`plotato.extra_plots.phylogeny`.

        Parameters
        ----------
        tree : str, nested mapping, or 2D ndarray of shape ``(n - 1, 4)``
            Tree structure as a Newick string, nested dictionary of clade
            branch lengths, or SciPy-style hierarchical linkage matrix.
        **kwargs : Any
            Additional options forwarded to
            :func:`plotato.extra_plots.phylogeny`, including ``orientation``,
            ``branch_color``, ``linewidth``, ``show_labels``, ``circular``,
            ``ladderize``, and ``node_size``.

        Returns
        -------
        Axes
            This axes for chaining.

        Examples
        --------
        >>> import plotato as plt
        >>> nwk = "((Alpha:0.15,Beta:0.22):0.18,(Gamma:0.31,(Delta:0.12,Epsilon:0.14):0.16):0.11);"
        >>> fig, ax = plt.subplots(refwidth=4.2, refheight=3.0)
        >>> ax.phylogeny(nwk, orientation="right", ladderize=True, node_size=16.0)
        >>> ax.format(title="Clade Phylogram")
        >>> fig.save("ax_phylogeny_clade.svg")
        """
        from . import extra_plots as _extra_plots

        return _extra_plots.phylogeny(self, tree, **kwargs)

    def circos(self, chromosomes: Any, **kwargs: Any) -> Any:
        r"""Render a circular genomic Circos ideogram with concentric tracks and synteny ribbons.

        Dispatches automatically between :func:`plotato.bio.cytometry_circos.circos`
        (standard genomic chromosome/track/ribbon plots) and
        :func:`plotato.extra_plots.circos` (legacy ``links``/``bed``/``heatmap``
        track specs).

        Parameters
        ----------
        chromosomes : mapping of str to float or sequence of (str, float) or sector specs
            Ordered chromosome/sector definitions specifying each sector's name
            and length (for example ``{"chr1": 249.0, "chr2": 242.0}`` or a
            list of ``(name, size)`` tuples).
        **kwargs : Any
            Concentric track definitions (``tracks``), synteny links
            (``ribbons`` or ``links``), angular spacing (``gap_deg``), color
            palettes, and label styling options forwarded to the Circos builder.

        Returns
        -------
        Axes or CircosResult
            Rendered axes or Circos result container returned by the underlying
            Circos implementation.

        Examples
        --------
        >>> import plotato as plt
        >>> chroms = {"chr1": 249.0, "chr2": 242.0, "chr3": 198.0, "chr4": 190.0}
        >>> links = [("chr1", 30.0, 75.0, "chr3", 40.0, 90.0), ("chr2", 80.0, 130.0, "chr4", 25.0, 70.0)]
        >>> fig, ax = plt.subplots(refwidth=4.0, refheight=4.0)
        >>> ax.circos(chroms, links=links)
        >>> ax.format(title="Synteny Ideogram")
        >>> fig.save("ax_circos_synteny.svg")
        """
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
        r"""Draw a circular Circos plot populated with genomic BED interval tracks.

        Convenience method delegating to :func:`plotato.extra_plots.circos_bed`.

        Parameters
        ----------
        sectors : mapping of str to float or sequence of (str, float)
            Chromosome/sector name-to-length definitions forming the outer
            ideogram ring.
        bed_records : sequence of BED tuples/dicts or str
            Genomic interval records ``(chrom, start, end[, name[, score]])``,
            dicts, or BED-formatted text lines to plot along the circular track.
        **kwargs : Any
            Additional styling and track options forwarded to
            :func:`plotato.extra_plots.circos_bed`.

        Returns
        -------
        Axes
            This axes for chaining.

        Examples
        --------
        >>> import plotato as plt
        >>> sectors = {"chr1": 100.0, "chr2": 85.0, "chr3": 70.0}
        >>> bed_rows = [("chr1", 10.0, 28.0, "Peak1", 0.9), ("chr2", 22.0, 46.0, "Peak2", 0.7), ("chr3", 15.0, 38.0, "Peak3", 0.8)]
        >>> fig, ax = plt.subplots(refwidth=3.8, refheight=3.8)
        >>> ax.circos_bed(sectors, bed_rows)
        >>> ax.format(title="Circular ChIP-seq Peaks")
        >>> fig.save("ax_circos_bed_peaks.svg")
        """
        from . import extra_plots as _extra_plots

        return _extra_plots.circos_bed(self, sectors, bed_records, **kwargs)

    def bed(self, bed_records: Any, **kwargs: Any) -> Axes:
        r"""Draw a linear genomic BED interval track on this axes.

        Convenience method delegating to :func:`plotato.extra_plots.bed`.

        Parameters
        ----------
        bed_records : sequence of BED tuples/dicts or str
            Genomic interval annotations ``(chrom, start, end[, name[, score]])``,
            dicts, or BED-formatted text lines to render as linear interval
            blocks.
        **kwargs : Any
            Additional layout and styling options forwarded to
            :func:`plotato.extra_plots.bed`.

        Returns
        -------
        Axes
            This axes for chaining.

        Examples
        --------
        >>> import plotato as plt
        >>> exons = [
        ...     ("chr1", 100, 320, "Exon1", 0.9),
        ...     ("chr1", 520, 760, "Exon2", 0.8),
        ...     ("chr1", 980, 1280, "Exon3", 0.95),
        ... ]
        >>> fig, ax = plt.subplots(refwidth=4.6, refheight=2.2)
        >>> ax.bed(exons)
        >>> ax.format(xlabel="Genomic position ($x$, bp)", title="Linear BED Intervals")
        >>> fig.save("ax_bed_exons.svg")
        """
        from . import extra_plots as _extra_plots

        return _extra_plots.bed(self, bed_records, **kwargs)

    def ecdf(self, data: Any, **kwargs: Any) -> Axes:
        r"""Draw an empirical cumulative distribution function (ECDF) or CCDF.

        Convenience method delegating to :func:`plotato.extra_plots.ecdf`.

        Parameters
        ----------
        data : array-like
            1D (or flattenable) numeric sample observations (non-finite values
            are excluded before sorting).
        **kwargs : Any
            Additional options forwarded to :func:`plotato.extra_plots.ecdf`,
            including ``complementary``, ``color``, ``linewidth``, and
            ``label``.

        Returns
        -------
        Axes
            This axes for chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> rng = np.random.default_rng(37)
        >>> wait_times = rng.exponential(scale=4.5, size=220)
        >>> fig, ax = plt.subplots(refwidth=4.2, refheight=2.6)
        >>> ax.ecdf(wait_times, color="#0f766e", linewidth=1.8, label="Empirical")
        >>> ax.format(xlabel="Inter-arrival time ($\\Delta t$, s)", ylabel="Cumulative probability ($F$)")
        >>> ax.legend(loc="lr")
        >>> fig.save("ax_ecdf_arrivals.svg")
        """
        from . import extra_plots as _extra_plots

        return _extra_plots.ecdf(self, data, **kwargs)
