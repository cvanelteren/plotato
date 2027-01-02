"""Histogram plotting methods (`hist`, `histh`) for Plotato Axes."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, TYPE_CHECKING, cast
from ._typing import ArrayLike
import numpy as np
from ._typing import (
    ColorLike,
    ColorSequence,
    CycleLike,
    DataContainer,
    DataKeyOrArray,
    GuidePlacement,
    LabelLike,
    OrientationKind,
)
from .colors import Cycle
from ._axes_helpers_coercion import _coerce_single_color
from .data import (
    compute_dodged_offsets,
    extract_1d_values,
    extract_grouped_hue,
    is_sequence_of_sequences,
    to_numeric_or_categorical,
)
from .rc import rc

if TYPE_CHECKING:
    from .axes import Axes


if TYPE_CHECKING:
    from ._typing_protocols import _AxesMixinHost as _MixinBase
else:
    _MixinBase = object


class _AxesStatsHistMixin(_MixinBase):
    """Histogram plotting methods (`hist`, `histh`) for Plotato Axes."""

    def hist(
        self,
        x: DataKeyOrArray | None = None,
        bins: int | Sequence[float] | str | None = None,
        range: tuple[float, float] | None = None,
        density: bool = False,
        cumulative: bool = False,
        orientation: OrientationKind | str = "vertical",
        *,
        horizontal: bool | None = None,
        data: DataContainer | None = None,
        hue: DataKeyOrArray | None = None,
        by: DataKeyOrArray | None = None,
        color: ColorLike | ColorSequence | None = None,
        fc: ColorLike | ColorSequence | None = None,
        facecolor: ColorLike | ColorSequence | None = None,
        edgecolor: ColorLike | None = None,
        ec: ColorLike | None = None,
        alpha: float = 0.85,
        label: LabelLike | None = None,
        labels: Sequence[str] | None = None,
        zorder: int | None = None,
        hatch: str | None = None,
        stacked: bool = False,
        stack: bool | None = None,
        fill: bool = True,
        histtype: str | None = None,
        linewidth: float | None = None,
        lw: float | None = None,
        cycle: CycleLike | None = None,
        cycle_kw: dict[str, object] | None = None,
        colorbar: GuidePlacement | None = None,
        colorbar_kw: dict[str, object] | None = None,
        legend: GuidePlacement | None = None,
        legend_kw: dict[str, object] | None = None,
        **extra_kwargs: object,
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
            bins_arg: object = int(bins)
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
        color_seq: list[str] | None = None
        if isinstance(color, (list, tuple, np.ndarray)) and not isinstance(
            color, (str, bytes)
        ):
            is_single_rgba = (
                (not isinstance(color, np.ndarray) or color.ndim == 1)
                and len(color) in (3, 4)
                and all(isinstance(v, (int, float, np.number)) for v in color)
            )
            if not is_single_rgba:
                color_seq = [
                    str(
                        _coerce_single_color(
                            cast("ColorLike | ColorSequence | None", c_item)
                        )
                        or c_item
                    )
                    for c_item in color
                ]

        def _series_color(idx: int) -> ColorLike | ColorSequence | None:
            if color_seq is not None and color_seq:
                return color_seq[idx % len(color_seq)]
            if color is not None:
                return color
            if call_colors:
                return call_colors[idx % len(call_colors)]
            return None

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
                        _series_color(idx)
                        if _series_color(idx) is not None
                        else default_cycle.color_at(idx)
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
                s_col = _series_color(idx)
                self._handle.add_bar(
                    self._id,
                    centers,
                    vals_f,
                    width=bin_w,
                    bottoms=cum_bottom.copy(),
                    horizontal=is_horiz,
                    color=_coerce_single_color(s_col),
                    edgecolor=_coerce_single_color(eff_ec),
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
                s_col = _series_color(idx)
                self._handle.add_bar(
                    self._id,
                    centers + offsets[idx],
                    vals_f,
                    width=bar_w,
                    bottoms=None,
                    horizontal=is_horiz,
                    color=_coerce_single_color(s_col),
                    edgecolor=_coerce_single_color(eff_ec),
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
                        color=_coerce_single_color(s_col),
                        edgecolor=_coerce_single_color(eff_ec),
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
            return cast("Axes", self)

        if data is None and is_sequence_of_sequences(x):
            if isinstance(x, np.ndarray):
                x_arr = cast(Any, x)
                seq = [x_arr[:, i] for i in _builtins.range(x_arr.shape[1])]
            else:
                seq = list(x)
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
            return cast("Axes", self)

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
            return cast("Axes", self)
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
            color=_coerce_single_color(use_col),
            edgecolor=_coerce_single_color(eff_ec),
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
        return cast("Axes", self)

    def histh(
        self, x: ArrayLike | None = None, bins: object = None, **kwargs: Any
    ) -> Axes:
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
