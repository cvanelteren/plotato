"""Primary `scatter` and horizontal `scatterx` methods for Plotato Axes."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any
import numpy as np
from ._axes_1d_scatter_group import (
    _parse_scatter_edgecolors,
    _try_dispatch_scatter_3d,
)
from ._axes_helpers import (
    Mappable,
    _coerce_zorder,
    _ArtistHandle,
    _coerce_single_color,
)
from ._typing import (
    AlphaLike,
    ArrayLike,
    ColorLike,
    ColormapLike,
    ColorSequence,
    CycleLike,
    DataContainer,
    DataKeyOrArray,
    ExtendKind,
    GuidePlacement,
    LabelLike,
    LevelsLike,
    MarkerLike,
    NormLike,
    NumericScalar,
    SizeLike,
    TransformLike,
)

if TYPE_CHECKING:
    from ._typing_protocols import _AxesMixinHost as _MixinBase
else:
    _MixinBase = object


class _Axes1DScatterMixin(_MixinBase):
    """Primary `scatter` and horizontal `scatterx` methods for Plotato Axes."""

    def scatter(
        self,
        *args: ArrayLike | NumericScalar | ColorLike | str,
        x: DataKeyOrArray | None = None,
        y: DataKeyOrArray | None = None,
        s: SizeLike | None = None,
        c: ColorLike | ColorSequence | str | None = None,
        data: DataContainer | None = None,
        hue: DataKeyOrArray | None = None,
        by: DataKeyOrArray | None = None,
        color: ColorLike | ColorSequence | None = None,
        fc: ColorLike | ColorSequence | None = None,
        facecolor: ColorLike | ColorSequence | None = None,
        facecolors: ColorLike | ColorSequence | None = None,
        cmap: ColormapLike | None = None,
        colormap: ColormapLike | None = None,
        cmap_kw: dict[str, object] | None = None,
        vmin: float | None = None,
        vmax: float | None = None,
        vcenter: float | None = None,
        norm: NormLike | None = None,
        norm_kw: dict[str, object] | None = None,
        levels: LevelsLike | None = None,
        values: LevelsLike | None = None,
        discrete: bool | None = None,
        robust: bool | float | tuple[float, float] | None = None,
        symmetric: bool = False,
        positive: bool = False,
        negative: bool = False,
        nozero: bool = False,
        extend: ExtendKind | str | None = None,
        marker: MarkerLike | None = None,
        ec: ColorLike | ColorSequence | None = None,
        edgecolor: ColorLike | ColorSequence | None = None,
        edgecolors: ColorLike | ColorSequence | None = None,
        edgewidth: float | None = None,
        linewidths: float | None = None,
        linewidth: float | None = None,
        lw: float | None = None,
        size: SizeLike | None = None,
        sizes: SizeLike | None = None,
        ms: SizeLike | None = None,
        markersize: SizeLike | None = None,
        area_size: bool | None = None,
        absolute_size: bool | None = None,
        smin: float | None = None,
        smax: float | None = None,
        inbounds: bool | None = None,
        alpha: AlphaLike = 1.0,
        label: LabelLike | None = None,
        labels: Sequence[str] | None = None,
        transform: TransformLike | None = None,
        zorder: float | None = None,
        means: bool = False,
        medians: bool = False,
        mean: bool = False,
        median: bool = False,
        barstds: bool | float | Sequence[float] | None = None,
        boxstds: bool | float | Sequence[float] | None = None,
        shadestds: bool | float | Sequence[float] | None = None,
        fadestds: bool | float | Sequence[float] | None = None,
        barstd: bool | float | Sequence[float] | None = None,
        boxstd: bool | float | Sequence[float] | None = None,
        shadestd: bool | float | Sequence[float] | None = None,
        fadestd: bool | float | Sequence[float] | None = None,
        barpctiles: bool | float | Sequence[float] | None = None,
        boxpctiles: bool | float | Sequence[float] | None = None,
        shadepctiles: bool | float | Sequence[float] | None = None,
        fadepctiles: bool | float | Sequence[float] | None = None,
        barpctile: bool | float | Sequence[float] | None = None,
        boxpctile: bool | float | Sequence[float] | None = None,
        shadepctile: bool | float | Sequence[float] | None = None,
        fadepctile: bool | float | Sequence[float] | None = None,
        cycle: CycleLike | None = None,
        cycle_kw: dict[str, object] | None = None,
        colorbar: GuidePlacement | None = None,
        colorbar_kw: dict[str, object] | None = None,
        legend: GuidePlacement | None = None,
        legend_kw: dict[str, object] | None = None,
        rasterize: bool = False,
        **extra_kwargs: object,
    ) -> Mappable | _ArtistHandle:
        r"""Draw a 2D (or ternary barycentric) scatter plot with color, size, and group mapping.

        Supports Matplotlib positional ``(x, y[, s[, c]])``, DataFrame
        ``data``/``hue``/``by`` grouping, continuous or discrete colormap
        encoding, marker area rescaling, column-wise uncertainty overlays, and
        pure-Rust ``rasterize=True`` datashading for millions of points.

        Parameters
        ----------
        *args : Any
            Positional coordinates ``(x, y)``, ``(x, y, s)``, or
            ``(x, y, s, c)`` (or ternary ``(t, l, r)`` on ternary axes).
        x : array-like, str, or None, optional
            1D x-coordinates or DataFrame column name when ``data`` is given.
        y : array-like, str, or None, optional
            1D y-coordinates or DataFrame column name when ``data`` is given.
        s : float, array-like, str, or None, optional
            Marker area(s) in points squared (scalar, per-point array, or
            column name in ``data``).
        c : str, sequence of str, array-like of float, or None, optional
            Single color, per-point color strings, or numeric scalar values
            mapped through ``cmap`` and ``norm``.
        data : DataFrame or mapping of str to array-like, optional
            Tabular container resolving ``x``, ``y``, ``s``, ``c``, ``hue``,
            and ``by`` column names.
        hue : str or array-like or None, optional
            Categorical grouping variable splitting points into color-cycled
            series.
        by : str or array-like or None, optional
            Alias for ``hue`` specifying the categorical grouping variable.
        color : str, sequence of str, or None, optional
            Uniform or per-series marker fill color when ``c`` is not numeric.
        fc : str, sequence of str, or None, optional
            Short alias for ``facecolor`` specifying marker fill color(s).
        facecolor : str, sequence of str, or None, optional
            Explicit marker face color(s) overriding ``color``.
        facecolors : str, sequence of str, or None, optional
            Plural Matplotlib alias for ``facecolor`` specifying marker fills.
        cmap : str, Colormap, or None, optional
            Colormap mapping numeric ``c`` values to marker colors.
        colormap : str, Colormap, or None, optional
            Long alias for ``cmap`` specifying the colormap.
        cmap_kw : dict of str to Any or None, optional
            Keyword arguments forwarded to :class:`~plotato.colors.Colormap`.
        vmin : float or None, optional
            Lower normalization bound for numeric ``c``.
        vmax : float or None, optional
            Upper normalization bound for numeric ``c``.
        vcenter : float or None, optional
            Diverging midpoint value for two-slope color normalization.
        norm : Normalize, str, or None, optional
            Color normalizer instance or name (e.g. ``'log'``, ``LogNorm``).
        norm_kw : dict of str to Any or None, optional
            Keyword arguments forwarded when constructing a named ``norm``.
        levels : int, sequence of float, or None, optional
            Discrete color level count or explicit monotonic level edges.
        values : sequence of float or None, optional
            Explicit discrete level centers (UltraPlot compatibility alias for
            ``levels``).
        discrete : bool or None, optional
            Whether to quantize continuous ``cmap`` values into discrete levels.
        robust : bool, float, or tuple of (float, float) or None, optional
            Compute color limits from robust percentiles (e.g. 2nd-98th) to
            reduce outlier sensitivity.
        symmetric : bool, default False
            Center color limits symmetrically around ``0`` or ``vcenter``.
        positive : bool, default False
            Restrict automatically derived color limits to non-negative values.
        negative : bool, default False
            Restrict automatically derived color limits to non-positive values.
        nozero : bool, default False
            Omit ``0`` from discrete auto-generated contour/color levels.
        extend : {'neither', 'both', 'min', 'max'} or None, optional
            Out-of-range colorbar extension arrows for color-mapped scatters.
        marker : str or None, optional
            Marker glyph symbol (e.g. ``'o'``, ``'s'``, ``'^'``, ``'D'``,
            ``'x'``).
        ec : str, sequence of str, or None, optional
            Short alias for ``edgecolor`` specifying marker outline color(s).
        edgecolor : str, sequence of str, or None, optional
            Marker outline stroke color (single string or per-point sequence).
        edgecolors : str, sequence of str, or None, optional
            Plural Matplotlib alias for ``edgecolor`` specifying outline colors.
        edgewidth : float or None, optional
            Marker outline stroke width in points.
        linewidths : float or None, optional
            Plural Matplotlib alias for ``edgewidth`` in points.
        linewidth : float or None, optional
            Alias for ``edgewidth`` in points.
        lw : float or None, optional
            Short alias for ``edgewidth`` in points.
        size : float or array-like or None, optional
            UltraPlot alias for ``s`` specifying marker size(s).
        sizes : float or array-like or None, optional
            Plural alias for ``s`` specifying marker size(s).
        ms : float or array-like or None, optional
            Marker diameter(s) in points (squared internally into area).
        markersize : float or array-like or None, optional
            Long alias for ``ms`` specifying marker diameter(s) in points.
        area_size : bool or None, optional
            If ``True``, treat ``s``/``size`` strictly as marker area in
            ``pt^2`` rather than linear diameter.
        absolute_size : bool or None, optional
            If ``True``, use ``s`` values directly without rescaling into
            ``[smin, smax]``.
        smin : float or None, optional
            Minimum marker size in ``pt^2`` when rescaling array ``s`` values.
        smax : float or None, optional
            Maximum marker size in ``pt^2`` when rescaling array ``s`` values.
        inbounds : bool or None, optional
            Restrict color-limit auto-scaling to points within explicit axes
            bounds.
        alpha : float or sequence of float, default 1.0
            Marker opacity in ``[0, 1]`` (scalar float or per-point sequence).
        label : str or sequence of str or None, optional
            Legend label string (or per-group sequence of labels) for scatter series.
        labels : sequence of str or None, optional
            Explicit per-group legend labels overriding ``label``.
        transform : Transform or str or None, optional
            Coordinate transform (e.g. ``ax.transAxes`` or geo CRS) applied to
            point positions.
        zorder : int or None, optional
            Drawing order relative to other artists.
        means : bool, default False
            Aggregate 2D replicate arrays by column mean.
        medians : bool, default False
            Aggregate 2D replicate arrays by column median.
        mean : bool, default False
            Singular alias for ``means``.
        median : bool, default False
            Singular alias for ``medians``.
        barstds : bool, float, or tuple, optional
            Draw standard-deviation error bars around aggregated means/medians.
        boxstds : bool, float, or tuple, optional
            Draw standard-deviation boxes around aggregated means/medians.
        shadestds : bool, float, or tuple, optional
            Draw shaded standard-deviation bands around aggregated points.
        fadestds : bool, float, or tuple, optional
            Draw lighter outer standard-deviation bands around aggregated points.
        barstd : bool, float, or tuple, optional
            Singular alias for ``barstds`` standard-deviation error bars.
        boxstd : bool, float, or tuple, optional
            Singular alias for ``boxstds`` standard-deviation boxes.
        shadestd : bool, float, or tuple, optional
            Singular alias for ``shadestds`` shaded standard-deviation bands.
        fadestd : bool, float, or tuple, optional
            Singular alias for ``fadestds`` outer standard-deviation bands.
        barpctiles : bool, float, or tuple, optional
            Draw percentile error bars around aggregated means/medians.
        boxpctiles : bool, float, or tuple, optional
            Draw percentile boxes around aggregated means/medians.
        shadepctiles : bool, float, or tuple, optional
            Draw shaded percentile envelopes around aggregated points.
        fadepctiles : bool, float, or tuple, optional
            Draw lighter outer percentile envelopes around aggregated points.
        barpctile : bool, float, or tuple, optional
            Singular alias for ``barpctiles`` percentile error bars.
        boxpctile : bool, float, or tuple, optional
            Singular alias for ``boxpctiles`` percentile boxes.
        shadepctile : bool, float, or tuple, optional
            Singular alias for ``shadepctiles`` shaded percentile bands.
        fadepctile : bool, float, or tuple, optional
            Singular alias for ``fadepctiles`` outer percentile bands.
        cycle : str, sequence of str, or Cycle, optional
            Custom property/color cycle applied across grouped scatter series.
        cycle_kw : dict of str to Any or None, optional
            Keyword arguments forwarded when building ``cycle``.
        colorbar : bool, str, or None, optional
            If truthy (or location string like ``'r'``), attach a colorbar for
            numeric ``c`` or ``rasterize=True``.
        colorbar_kw : dict of str to Any or None, optional
            Keyword arguments forwarded to ``self.colorbar()``.
        legend : bool, str, or None, optional
            If truthy (or location string like ``'ur'``), attach a legend.
        legend_kw : dict of str to Any or None, optional
            Keyword arguments forwarded to ``self.legend()``.
        rasterize : bool, default False
            When ``True``, delegate to :meth:`datashade` with ``kind="points"``
            for high-speed pure-Rust raster aggregation of millions of points.
        **extra_kwargs : Any
            Additional UltraPlot/Matplotlib scatter keyword arguments.

        Returns
        -------
        Mappable or _ArtistHandle
            :class:`~plotato.axes.Mappable` when ``c`` is numeric or
            ``rasterize=True`` (usable with ``colorbar``), otherwise an artist
            handle.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> rng = np.random.default_rng(7)
        >>> x = rng.normal(0.0, 1.0, size=180)
        >>> y = 0.7 * x + rng.normal(0.0, 0.55, size=180)
        >>> temp = np.hypot(x, y)
        >>> fig, ax = plt.subplots(refwidth=4.2, refheight=3.2)
        >>> m = ax.scatter(x, y, s=34.0, c=temp, cmap="viridis", alpha=0.88, colorbar="r",
        ...                colorbar_kw={"label": "Radial distance ($r$)"})
        >>> ax.format(xlabel="Component 1 ($x_1$)", ylabel="Component 2 ($x_2$)")
        >>> fig.save("scatter_radial_field.svg")
        """
        zorder = _coerce_zorder(zorder)
        if inbounds:
            self._handle.format_axes(self._id, inbounds=True)
        if rasterize:
            return self._scatter_rasterize(
                args,
                x=x,
                y=y,
                c=c,
                data=data,
                color=color,
                cmap=cmap,
                colormap=colormap,
                vmin=vmin,
                vmax=vmax,
                norm=norm,
                values=values,
                alpha=alpha,
                label=label,
                labels=labels,
                zorder=zorder,
                colorbar=colorbar,
                colorbar_kw=colorbar_kw,
                legend=legend,
                legend_kw=legend_kw,
                extra_kwargs=extra_kwargs,
            )

        if self._is_3d and data is None:
            res3 = _try_dispatch_scatter_3d(
                self,
                args,
                x=x,
                y=y,
                s=s,
                c=c,
                size=size,
                sizes=sizes,
                ms=ms,
                markersize=markersize,
                color=color,
                fc=fc,
                facecolor=facecolor,
                facecolors=facecolors,
                cmap=cmap,
                colormap=colormap,
                vmin=vmin,
                vmax=vmax,
                alpha=alpha,
                label=label,
                labels=labels,
                marker=marker,
                colorbar=colorbar,
                colorbar_kw=colorbar_kw,
                legend=legend,
                legend_kw=legend_kw,
                extra_kwargs=extra_kwargs,
            )
            if res3 is not None:
                return res3

        x, y, s, c, auto_x_from_1arg = self._scatter_parse_positional_args(
            args, data=data, x=x, y=y, s=s, c=c
        )

        raw_cmap = cmap if cmap is not None else colormap
        eff_ec = (
            edgecolor
            if edgecolor is not None
            else (edgecolors if edgecolors is not None else ec)
        )
        resolved_ec, per_point_edgecolors = _parse_scatter_edgecolors(eff_ec)
        resolved_ew = (
            edgewidth
            if edgewidth is not None
            else (
                linewidths
                if linewidths is not None
                else (linewidth if linewidth is not None else lw)
            )
        )
        eff_fc = (
            fc
            if fc is not None
            else (facecolor if facecolor is not None else facecolors)
        )
        eff_label = labels if labels is not None else label
        sc_n_hint = 1
        if data is None and hue is None and by is None and y is not None:
            sy_pr = np.asarray(y)
            if sy_pr.ndim == 2:
                sc_n_hint = int(sy_pr.shape[1])
        sc_cycle_info = self._resolve_call_cycle_entries(
            cycle, cycle_kw, n_items=sc_n_hint
        )
        sc_call_entries: list[dict[str, object]] | None = (
            sc_cycle_info[0] if sc_cycle_info is not None else None
        )
        sc_call_offset: int = sc_cycle_info[1] if sc_cycle_info is not None else 0
        call_colors: list[str] | None = (
            [str(e["color"]) for e in sc_call_entries if "color" in e]
            if sc_call_entries is not None
            else None
        ) or None

        def _sc_cycle_prop(idx_i: int, *keys: str) -> object:
            if sc_call_entries is None:
                return None
            ent = sc_call_entries[(sc_call_offset + idx_i) % len(sc_call_entries)]
            for k in keys:
                if k in ent and ent[k] is not None:
                    return ent[k]
            return None

        eff_s = self._scatter_resolve_sizes(
            data=data,
            s=s,
            size=size,
            sizes=sizes,
            ms=ms,
            markersize=markersize,
            area_size=area_size,
            absolute_size=absolute_size,
            smin=smin,
            smax=smax,
            sc_call_entries=sc_call_entries,
        )
        if alpha is None:
            eff_alpha = 1.0
        elif isinstance(alpha, (list, tuple, np.ndarray)):
            a_vals = [
                float(v)
                for v in np.asarray(alpha, dtype=object).ravel()
                if v is not None and np.isfinite(float(v))
            ]
            eff_alpha = float(np.mean(a_vals)) if a_vals else 1.0
        else:
            eff_alpha = float(np.asarray(alpha, dtype=np.float64))
            if not np.isfinite(eff_alpha):
                eff_alpha = 1.0

        resolved_color, c_values, per_point_str_colors = self._scatter_resolve_colors(
            data=data, c=c, color=color, eff_fc=eff_fc
        )

        eff_means = bool(means or mean)
        eff_medians = bool(medians or median)
        eff_barstds = barstds if barstds is not None else barstd
        eff_boxstds = boxstds if boxstds is not None else boxstd
        eff_shadestds = shadestds if shadestds is not None else shadestd
        eff_fadestds = fadestds if fadestds is not None else fadestd
        eff_barpctiles = barpctiles if barpctiles is not None else barpctile
        eff_boxpctiles = boxpctiles if boxpctiles is not None else boxpctile
        eff_shadepctiles = shadepctiles if shadepctiles is not None else shadepctile
        eff_fadepctiles = fadepctiles if fadepctiles is not None else fadepctile

        def _scatter_mappable(vals: object) -> Mappable:
            m_obj = self._resolve_2d_style(
                vals,
                cmap=raw_cmap,
                cmap_kw=cmap_kw,
                norm=norm,
                norm_kw=norm_kw,
                levels=levels,
                values_centers=values,
                discrete=discrete,
                vmin=vmin,
                vmax=vmax,
                vcenter=vcenter,
                robust=robust,
                symmetric=symmetric,
                positive=positive,
                negative=negative,
                nozero=nozero,
                extend=extend,
                default_discrete=False,
            )
            m_obj._array = np.asarray(vals, dtype=np.float64)
            m_obj._sizes = eff_s
            m_obj._edgecolors = (
                np.empty((0, 4), dtype=np.float64) if resolved_ec is None else None
            )
            return m_obj

        transformed_res = self._scatter_emit_wcs_or_transformed(
            x=x,
            y=y,
            transform=transform,
            c_values=c_values,
            scatter_mappable=_scatter_mappable,
            raw_cmap=raw_cmap,
            cmap_kw=cmap_kw,
            norm=norm,
            vmin=vmin,
            vmax=vmax,
            resolved_color=resolved_color,
            call_colors=call_colors,
            eff_s=eff_s,
            marker=marker,
            resolved_ec=resolved_ec,
            resolved_ew=resolved_ew,
            eff_alpha=eff_alpha,
            eff_label=eff_label,
            zorder=zorder,
            colorbar=colorbar,
            colorbar_kw=colorbar_kw,
            legend=legend,
            legend_kw=legend_kw,
        )
        if transformed_res is not None:
            return transformed_res

        has_stat_reduction = bool(eff_means or eff_medians) or any(
            v is not None and v is not False
            for v in (
                eff_barstds,
                eff_boxstds,
                eff_shadestds,
                eff_fadestds,
                eff_barpctiles,
                eff_boxpctiles,
                eff_shadepctiles,
                eff_fadepctiles,
            )
        )
        if data is None and hue is None and by is None and y is not None:
            y_arr = np.asarray(y)
            if y_arr.ndim == 2:
                return self._scatter_emit_2d_y(
                    x=x,
                    y_2d=np.asarray(y_arr, dtype=np.float64),
                    auto_x_from_1arg=auto_x_from_1arg,
                    has_stat_reduction=has_stat_reduction,
                    eff_means=eff_means,
                    eff_medians=eff_medians,
                    eff_barstds=eff_barstds,
                    eff_boxstds=eff_boxstds,
                    eff_shadestds=eff_shadestds,
                    eff_fadestds=eff_fadestds,
                    eff_barpctiles=eff_barpctiles,
                    eff_boxpctiles=eff_boxpctiles,
                    eff_shadepctiles=eff_shadepctiles,
                    eff_fadepctiles=eff_fadepctiles,
                    eff_s=eff_s,
                    c_values=c_values,
                    scatter_mappable=_scatter_mappable,
                    sc_cycle_prop=_sc_cycle_prop,
                    resolved_color=resolved_color,
                    call_colors=call_colors,
                    raw_cmap=raw_cmap,
                    cmap_kw=cmap_kw,
                    norm=norm,
                    vmin=vmin,
                    vmax=vmax,
                    marker=marker,
                    resolved_ec=resolved_ec,
                    resolved_ew=resolved_ew,
                    eff_alpha=eff_alpha,
                    eff_label=eff_label,
                    zorder=zorder,
                    colorbar=colorbar,
                    colorbar_kw=colorbar_kw,
                    legend=legend,
                    legend_kw=legend_kw,
                )

        return self._scatter_emit_grouped(
            data=data,
            x=x,
            y=y,
            hue=hue,
            by=by,
            c_values=c_values,
            eff_s=eff_s,
            per_point_str_colors=per_point_str_colors,
            per_point_edgecolors=per_point_edgecolors,
            resolved_color=resolved_color,
            resolved_ec=resolved_ec,
            resolved_ew=resolved_ew,
            eff_alpha=eff_alpha,
            eff_label=eff_label,
            marker=marker,
            inbounds=inbounds,
            raw_cmap=raw_cmap,
            cmap_kw=cmap_kw,
            norm=norm,
            vmin=vmin,
            vmax=vmax,
            zorder=zorder,
            sc_cycle_prop=_sc_cycle_prop,
            scatter_mappable=_scatter_mappable,
            colorbar=colorbar,
            colorbar_kw=colorbar_kw,
            legend=legend,
            legend_kw=legend_kw,
        )

    def scatterx(
        self, y: ArrayLike, x: ArrayLike | None = None, **kwargs: Any
    ) -> Mappable | _ArtistHandle:
        r"""Draw a 2D scatter plot with swapped positional order ``(y, x)``.

        Convenience counterpart to :meth:`scatter` where the first positional
        argument provides vertical coordinates ``y`` (useful for depth/altitude
        scatter profiles).

        Parameters
        ----------
        y : array-like
            Vertical y-coordinates (or plotted against ``x = arange(len(y))``
            when ``x`` is ``None``).
        x : array-like or None, optional
            Horizontal x-coordinates matching ``y``.
        **kwargs : Any
            Additional styling and color-mapping arguments forwarded to
            :meth:`scatter`.

        Returns
        -------
        Mappable or _ArtistHandle
            Handle returned by :meth:`scatter`.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> rng = np.random.default_rng(12)
        >>> depth = np.linspace(5.0, 180.0, 45)
        >>> oxygen = 260.0 - 0.9 * depth + rng.normal(0.0, 12.0, size=depth.size)
        >>> fig, ax = plt.subplots(refwidth=3.2, refheight=3.6)
        >>> ax.scatterx(depth, oxygen, s=28.0, color="#1d4ed8", alpha=0.85)
        >>> ax.format(xlabel="Dissolved O$_2$ ($c$, umol/kg)", ylabel="Depth ($z$, m)", yreverse=True)
        >>> fig.save("scatterx_oxygen_depth.svg")
        """
        if x is None:
            y_arr = np.asarray(y)
            x_arr = np.arange(len(y_arr), dtype=np.float64)
            return self.scatter(x_arr, y, **kwargs)
        return self.scatter(x, y, **kwargs)
