"""2D scalar/vector field, triangulation, datashade, and 3D plotting methods for Plotato Axes."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

from . import plot_types as _plot_types
from ._axes_helpers import (
    _VALID_EXTEND,
    Mappable,
    _centers_to_edges,
    _coerce_fontsize_pt,
    _coerce_single_color,
    _compute_nice_level_edges,
    _format_xarray_label,
    _is_diverging_cmap,
    _is_duck_xarray_dataarray,
    _parse_mpl_fmt,
    _parse_pctile_spec,
    _parse_std_spec,
    _reproject_wcs_2d_grid,
    _slice_nd_plane,
    _unwrap_plotato_spec,
    _wrap_globe_grid,
)
from ._layers3d import _AxesLayers3DMixin
from .colors import Colormap, Cycle, _lookup_custom_cmap, parse_color_rgba, rgba_to_hex
from .data import extract_xy, to_numeric_or_categorical
from .rc import rc
from .scales import DiscreteNorm, DivergingNorm
from .scales import Norm as _resolve_norm
from .units import edges as _compute_edges
from .wcs import _is_wcs_transform

if TYPE_CHECKING:
    from .axes import Axes


class _Axes2DMixin(_AxesLayers3DMixin):
    """2D scalar/vector field, triangulation, datashade, and 3D plotting methods for Plotato Axes."""

    def _resolve_2d_style(
        self,
        values: Any,
        *,
        cmap: Any = None,
        colormap: Any = None,
        colors: Any = None,
        cmap_kw: dict[str, Any] | None = None,
        sequential: bool = False,
        cyclic: bool = False,
        diverging: bool | None = None,
        qualitative: bool = False,
        norm: Any = None,
        norm_kw: dict[str, Any] | None = None,
        levels: Any = None,
        values_centers: Any = None,
        discrete: bool | None = None,
        vmin: float | None = None,
        vmax: float | None = None,
        vcenter: float | None = None,
        robust: bool | float | tuple[float, float] | None = None,
        symmetric: bool = False,
        positive: bool = False,
        negative: bool = False,
        nozero: bool = False,
        extend: str | None = None,
        default_discrete: bool = False,
        preserve_existing_boundary_norm: bool = False,
    ) -> Mappable:
        """Unified 2D colormap, bounds, norm, and discrete-levels pipeline."""
        if extend is not None and str(extend).strip().lower() not in _VALID_EXTEND:
            raise ValueError(
                f"extend must be one of {sorted(_VALID_EXTEND)}, got {extend!r}"
            )
        if norm is not None and vcenter is not None:
            raise ValueError("Cannot specify both 'norm' and 'vcenter'")

        raw_cmap = cmap if cmap is not None else colormap
        if raw_cmap is None and colors is not None:
            if isinstance(colors, str):
                raw_cmap = Colormap([colors, colors])
            elif isinstance(colors, (list, tuple, np.ndarray)):
                raw_cmap = Colormap(list(colors))

        eff_norm: Any = norm
        if eff_norm is not None and norm_kw:
            eff_norm = _resolve_norm(eff_norm, **norm_kw)
        elif eff_norm is not None and (
            isinstance(eff_norm, str) or not hasattr(eff_norm, "to_plotato_spec")
        ):
            # Coerce Matplotlib norms (e.g. `matplotlib.colors.BoundaryNorm`) and string names
            # early so explicit boundaries are preserved cleanly before level inference.
            if not isinstance(eff_norm, dict):
                eff_norm = _resolve_norm(eff_norm)

        # Extract any explicit discrete boundaries already encoded on `eff_norm`
        # (e.g. `BoundaryNorm`, `DiscreteNorm`, or `{"kind": "boundary", "boundaries": ...}`).
        norm_explicit_boundaries: list[float] | None = None
        if eff_norm is not None:
            raw_b = None
            if isinstance(eff_norm, dict) and str(eff_norm.get("kind", "")).lower() in (
                "boundary",
                "discrete",
            ):
                raw_b = eff_norm.get("boundaries")
            elif getattr(eff_norm, "kind", None) in ("boundary", "discrete"):
                raw_b = getattr(eff_norm, "boundaries", None)
                if raw_b is None:
                    raw_b = getattr(eff_norm, "levels", None)
            elif hasattr(eff_norm, "boundaries"):
                raw_b = getattr(eff_norm, "boundaries", None)
            if raw_b is not None:
                b_arr = np.asarray(raw_b, dtype=np.float64).ravel()
                b_arr = b_arr[np.isfinite(b_arr)]
                if b_arr.size >= 2:
                    norm_explicit_boundaries = b_arr.tolist()

        lo: float | None = float(vmin) if vmin is not None else None
        hi: float | None = float(vmax) if vmax is not None else None
        if eff_norm is not None:
            if lo is None and getattr(eff_norm, "vmin", None) is not None:
                lo = float(eff_norm.vmin)
            if hi is None and getattr(eff_norm, "vmax", None) is not None:
                hi = float(eff_norm.vmax)

        arr = np.asarray(values, dtype=np.float64)
        finite = arr[np.isfinite(arr)]
        if lo is None or hi is None:
            if finite.size == 0:
                auto_lo, auto_hi = 0.0, 1.0
            elif robust is not None and robust is not False:
                if robust is True:
                    pmin, pmax = 2.0, 98.0
                elif isinstance(robust, (tuple, list, np.ndarray)) and len(robust) == 2:
                    pmin, pmax = float(robust[0]), float(robust[1])
                else:
                    pct = float(robust)
                    if pct <= 50.0:
                        pmin, pmax = pct, 100.0 - pct
                    else:
                        tail = (100.0 - pct) * 0.5
                        pmin, pmax = tail, 100.0 - tail
                auto_lo = float(np.percentile(finite, pmin))
                auto_hi = float(np.percentile(finite, pmax))
            else:
                auto_lo = float(np.min(finite))
                auto_hi = float(np.max(finite))
            if lo is None:
                lo = auto_lo
            if hi is None:
                hi = auto_hi

        if raw_cmap is None:
            if cyclic:
                raw_cmap = "twilight"
            elif diverging is True:
                raw_cmap = rc.get("cmap.diverging", "BuRd")
            elif qualitative:
                raw_cmap = "tab10"
            elif sequential or diverging is False:
                raw_cmap = self._default_cmap()
            elif not positive and not negative and lo < 0.0 < hi:
                raw_cmap = rc.get("cmap.diverging", "BuRd")
        resolved_cmap = self._register_cmap(raw_cmap, cmap_kw=cmap_kw)

        if positive and vmin is None:
            lo = 0.0
        if negative and vmax is None:
            hi = 0.0
        if symmetric:
            m = max(abs(lo), abs(hi))
            lo, hi = -m, m

        if vcenter is not None and eff_norm is None:
            eff_norm = DivergingNorm(
                vcenter=float(vcenter), vmin=lo, vmax=hi, fair=True
            )
        elif (
            eff_norm is None
            and vcenter is None
            and not symmetric
            and not positive
            and not negative
            and lo < 0.0 < hi
            and _is_diverging_cmap(raw_cmap, resolved_cmap)
        ):
            eff_norm = DivergingNorm(vcenter=0.0, vmin=lo, vmax=hi, fair=True)

        resolved_levels: list[float] | None = None
        if values_centers is not None:
            vc_arr = np.asarray(values_centers, dtype=np.float64).ravel()
            edges = _compute_edges(vc_arr).tolist()
            if len(edges) >= 2:
                resolved_levels = [float(v) for v in edges]
        elif levels is not None:
            if isinstance(levels, (int, np.integer)):
                resolved_levels = _compute_nice_level_edges(lo, hi, int(levels))
            else:
                lvl_arr = np.asarray(levels, dtype=np.float64).ravel()
                lvl_arr = lvl_arr[np.isfinite(lvl_arr)]
                if lvl_arr.size >= 2:
                    resolved_levels = lvl_arr.tolist()
        elif norm_explicit_boundaries is not None:
            resolved_levels = list(norm_explicit_boundaries)
        elif discrete is True or (discrete is None and default_discrete):
            n_target = 10
            if isinstance(raw_cmap, Colormap):
                if raw_cmap.discrete is not None:
                    n_target = max(2, int(raw_cmap.discrete))
                elif (
                    getattr(raw_cmap, "listmode", None) != "discrete"
                    and not raw_cmap._is_builtin
                    and 2 <= len(raw_cmap._stops) <= 16
                ):
                    n_target = len(raw_cmap._stops)
            resolved_levels = _compute_nice_level_edges(lo, hi, n_target)

        if nozero and resolved_levels is not None:
            filtered = [v for v in resolved_levels if abs(v) > 1e-12]
            if len(filtered) >= 2:
                resolved_levels = filtered

        if resolved_levels is not None and len(resolved_levels) >= 2:
            if vmin is None and not symmetric:
                lo = resolved_levels[0]
            if vmax is None and not symmetric:
                hi = resolved_levels[-1]
            if isinstance(eff_norm, DivergingNorm):
                if vmin is None and not symmetric:
                    eff_norm.vmin = lo
                if vmax is None and not symmetric:
                    eff_norm.vmax = hi
            if (
                isinstance(raw_cmap, Colormap)
                and getattr(raw_cmap, "listmode", None) == "discrete"
            ):
                n_bins = max(1, len(resolved_levels) - 1)
                self._cmap_counter += 1
                unique_disc = f"__mp_disc_{self._id}_{self._cmap_counter}"
                disc_lut = raw_cmap.to_discrete_cyclic_lut(n_bins, 256)
                self._handle.register_colormap(unique_disc, disc_lut)
                self._registered_cmaps[unique_disc] = Colormap(
                    [
                        (r / 255.0, g / 255.0, b / 255.0, a / 255.0)
                        for r, g, b, a in disc_lut
                    ]
                )
                resolved_cmap = unique_disc
            if discrete is not False and (
                discrete is True
                or default_discrete
                or levels is not None
                or values_centers is not None
            ):
                if getattr(eff_norm, "kind", None) not in ("boundary", "discrete"):
                    eff_norm = DiscreteNorm(resolved_levels, norm=eff_norm)

        if eff_norm is not None:
            norm_spec = _unwrap_plotato_spec(eff_norm)
            existing_kind = getattr(self, "_color_norm_kind", None)
            has_existing_mappable = bool(getattr(self, "collections", ()))
            if not (
                preserve_existing_boundary_norm
                and (existing_kind in ("boundary", "discrete") or has_existing_mappable)
            ):
                self._handle.format_axes(self._id, color_norm=norm_spec)
                self._record_color_norm_kind(norm_spec)

        mappable = Mappable(
            resolved_cmap,
            float(lo),
            float(hi),
            self._id,
            levels=resolved_levels,
            norm=eff_norm,
            extend=extend,
        )
        self._last_mappable = mappable
        return mappable

    def _annotate_2d_cells(
        self,
        arr: np.ndarray,
        x_centers: np.ndarray,
        y_centers: np.ndarray,
        mappable: Mappable,
        *,
        alpha: float = 1.0,
        fmt: Any = None,
        default_fontsize: float = 7.5,
        labels: Any = True,
        labels_kw: Mapping[str, Any] | None = None,
    ) -> None:
        """Emit per-cell numeric labels on 2D plots with automatic dark/light contrast."""
        from .tickers import SimpleFormatter

        kw = dict(labels_kw) if labels_kw is not None else {}
        explicit_color = kw.pop("color", kw.pop("c", None))
        eff_fmt = kw.pop("fmt", fmt)
        if eff_fmt is None and isinstance(labels, str):
            eff_fmt = labels
        elif eff_fmt is None and callable(labels):
            eff_fmt = labels
        default_formatter = (
            SimpleFormatter(precision=2, zerotrim=True) if eff_fmt is None else None
        )
        eff_fs = kw.pop("fontsize", kw.pop("size", default_fontsize))
        eff_ha = kw.pop("ha", kw.pop("horizontalalignment", "center"))
        eff_va = kw.pop("va", kw.pop("verticalalignment", "center"))

        cm: Colormap | None = None
        u_arr: np.ndarray | None = None
        bg_rgb = (1.0, 1.0, 1.0)
        if explicit_color is None:
            cm = self._registered_cmaps.get(mappable.colormap)
            if cm is None:
                cm = Colormap(mappable.colormap)
            u_arr = _plot_types._eval_norm_array(
                arr, mappable.vmin, mappable.vmax, mappable.norm
            )
            if self._facecolor is not None:
                try:
                    fr, fg, fb, _ = parse_color_rgba(self._facecolor)
                    bg_rgb = (fr, fg, fb)
                except Exception:
                    bg_rgb = (1.0, 1.0, 1.0)
            elif self._figure is not None:
                theme_name = str(getattr(self._figure, "_theme", "")).strip().lower()
                if theme_name == "dark":
                    bg_rgb = (0.11, 0.12, 0.14)

        eff_alpha = max(0.0, min(1.0, float(alpha)))
        nrows, ncols = arr.shape
        for r in range(nrows):
            yc = float(y_centers[r])
            for c in range(ncols):
                val = float(arr[r, c])
                if not np.isfinite(val):
                    continue
                if explicit_color is not None:
                    txt_col = explicit_color
                else:
                    assert cm is not None and u_arr is not None
                    rgba = cm.sample_rgba(float(u_arr[r, c]))
                    a_blend = max(0.0, min(1.0, float(rgba[3]) * eff_alpha))
                    rr = rgba[0] * a_blend + bg_rgb[0] * (1.0 - a_blend)
                    gg = rgba[1] * a_blend + bg_rgb[1] * (1.0 - a_blend)
                    bb = rgba[2] * a_blend + bg_rgb[2] * (1.0 - a_blend)
                    luma = 0.2126 * rr + 0.7152 * gg + 0.0722 * bb
                    txt_col = "#ffffff" if luma < 0.45 else "#111827"

                if default_formatter is not None:
                    txt = default_formatter(val)
                elif callable(eff_fmt):
                    txt = str(eff_fmt(val))
                elif "%" in str(eff_fmt):
                    txt = str(eff_fmt) % val
                else:
                    txt = format(val, str(eff_fmt))

                self.text(
                    float(x_centers[c]),
                    yc,
                    txt,
                    color=txt_col,
                    fontsize=eff_fs,
                    ha=eff_ha,
                    va=eff_va,
                    **kw,
                )

    def _draw_2d_stat_reduction(
        self,
        x_num: np.ndarray,
        y_2d: np.ndarray,
        *,
        means: bool,
        medians: bool,
        barstds: Any,
        boxstds: Any,
        shadestds: Any,
        fadestds: Any,
        barpctiles: Any,
        boxpctiles: Any,
        shadepctiles: Any,
        fadepctiles: Any,
        color: str | None,
        alpha: float,
        zorder: int | None,
    ) -> np.ndarray:
        """Compute 2D column-wise mean/median and draw requested std/percentile envelopes and bars."""
        if y_2d.shape[0] == x_num.size:
            data_mat = y_2d
            axis = 1
        elif y_2d.shape[1] == x_num.size:
            data_mat = y_2d
            axis = 0
        else:
            data_mat = y_2d
            axis = 1

        use_median = bool(medians) or (
            not means
            and any(
                v is not None and v is not False
                for v in (barpctiles, boxpctiles, shadepctiles, fadepctiles)
            )
        )
        center = (
            np.nanmedian(data_mat, axis=axis)
            if use_median
            else np.nanmean(data_mat, axis=axis)
        )
        std = (
            np.nanstd(data_mat, axis=axis)
            if any(
                v is not None and v is not False
                for v in (barstds, boxstds, shadestds, fadestds)
            )
            else None
        )

        # Back-to-front: fade -> shade -> bar -> box
        if fadestds is not None and fadestds is not False and std is not None:
            s_lo, s_hi = _parse_std_spec(fadestds, (-3.0, 3.0))
            self.fill_between(
                x_num,
                center + s_lo * std,
                center + s_hi * std,
                color=color,
                alpha=0.15,
                zorder=zorder,
            )
        if fadepctiles is not None and fadepctiles is not False:
            p_lo, p_hi = _parse_pctile_spec(fadepctiles, (10.0, 90.0))
            lo_arr, hi_arr = np.nanpercentile(data_mat, [p_lo, p_hi], axis=axis)
            self.fill_between(
                x_num, lo_arr, hi_arr, color=color, alpha=0.15, zorder=zorder
            )

        if shadestds is not None and shadestds is not False and std is not None:
            s_lo, s_hi = _parse_std_spec(shadestds, (-1.0, 1.0))
            self.fill_between(
                x_num,
                center + s_lo * std,
                center + s_hi * std,
                color=color,
                alpha=0.35,
                zorder=zorder,
            )
        if shadepctiles is not None and shadepctiles is not False:
            p_lo, p_hi = _parse_pctile_spec(shadepctiles, (25.0, 75.0))
            lo_arr, hi_arr = np.nanpercentile(data_mat, [p_lo, p_hi], axis=axis)
            self.fill_between(
                x_num, lo_arr, hi_arr, color=color, alpha=0.35, zorder=zorder
            )

        if barstds is not None and barstds is not False and std is not None:
            s_lo, s_hi = _parse_std_spec(barstds, (-3.0, 3.0))
            lo_err = np.abs(s_lo * std)
            hi_err = np.abs(s_hi * std)
            self.errorbar(
                x_num,
                center,
                yerr=np.vstack([lo_err, hi_err]),
                color=color,
                linewidth=1.0,
                capsize=2.5,
                marker=None,
                alpha=float(alpha),
                zorder=zorder,
            )
        if barpctiles is not None and barpctiles is not False:
            p_lo, p_hi = _parse_pctile_spec(barpctiles, (0.0, 100.0))
            lo_arr, hi_arr = np.nanpercentile(data_mat, [p_lo, p_hi], axis=axis)
            self.errorbar(
                x_num,
                center,
                yerr=np.vstack(
                    [np.maximum(0.0, center - lo_arr), np.maximum(0.0, hi_arr - center)]
                ),
                color=color,
                linewidth=1.0,
                capsize=2.5,
                marker=None,
                alpha=float(alpha),
                zorder=zorder,
            )

        if boxstds is not None and boxstds is not False and std is not None:
            s_lo, s_hi = _parse_std_spec(boxstds, (-1.0, 1.0))
            lo_err = np.abs(s_lo * std)
            hi_err = np.abs(s_hi * std)
            self.errorbar(
                x_num,
                center,
                yerr=np.vstack([lo_err, hi_err]),
                color=color,
                linewidth=3.5,
                capsize=0.0,
                marker=None,
                alpha=float(alpha),
                zorder=zorder,
            )
        if boxpctiles is not None and boxpctiles is not False:
            p_lo, p_hi = _parse_pctile_spec(boxpctiles, (25.0, 75.0))
            lo_arr, hi_arr = np.nanpercentile(data_mat, [p_lo, p_hi], axis=axis)
            self.errorbar(
                x_num,
                center,
                yerr=np.vstack(
                    [np.maximum(0.0, center - lo_arr), np.maximum(0.0, hi_arr - center)]
                ),
                color=color,
                linewidth=3.5,
                capsize=0.0,
                marker=None,
                alpha=float(alpha),
                zorder=zorder,
            )

        return np.asarray(center, dtype=np.float64)

    def imshow(
        self,
        X: Any = None,
        *,
        z: Any = None,
        data: Any = None,
        cmap: Any = None,
        colormap: Any = None,
        colors: Any = None,
        cmap_kw: dict[str, Any] | None = None,
        sequential: bool = False,
        cyclic: bool = False,
        diverging: bool | None = None,
        qualitative: bool = False,
        vmin: float | None = None,
        vmax: float | None = None,
        vcenter: float | None = None,
        norm: Any = None,
        norm_kw: dict[str, Any] | None = None,
        levels: Any = None,
        values: Any = None,
        discrete: bool | None = None,
        robust: bool | float | tuple[float, float] | None = None,
        symmetric: bool = False,
        positive: bool = False,
        negative: bool = False,
        nozero: bool = False,
        extend: str | None = None,
        extent: Sequence[float] | None = None,
        origin: str = "upper",
        origin_lower: bool | None = None,
        interpolation: str = "nearest",
        slices: Sequence[str | int] | None = None,
        transform: Any = None,
        inbounds: bool | None = None,
        autoformat: bool = True,
        alpha: float = 1.0,
        label: str | None = None,
        labels: Any = None,
        labels_kw: Mapping[str, Any] | None = None,
        zorder: int | None = None,
        colorbar: Any = None,
        colorbar_kw: dict[str, Any] | None = None,
        legend: Any = None,
        legend_kw: dict[str, Any] | None = None,
        **extra_kwargs: Any,
    ) -> Mappable:
        r"""Display a 2D raster image (or sliced ND array) with colormap normalization.

        Renders scalar ``(M, N)`` matrices via colormap normalization or direct
        RGB/RGBA ``(M, N, 3|4)`` images, with support for UltraPlot smart
        diverging/symmetric/robust limits, xarray coordinate autoformatting,
        cell-value labels, and attached colorbars.

        Parameters
        ----------
        X : 2D/3D array-like, DataArray, or None, optional
            Scalar image array of shape ``(M, N)``, RGB/RGBA image of shape
            ``(M, N, 3)`` or ``(M, N, 4)``, or xarray DataArray (or column/var
            name when ``data`` is passed).
        z : 2D array-like, str, or None, optional
            Alias for ``X`` supplying the 2D scalar field or variable name in
            ``data``.
        data : Dataset, DataFrame, or mapping of str to array-like, optional
            Container resolving string keys for ``X``/``z``.
        cmap : str, Colormap, or None, optional
            Colormap name or :class:`~plotato.colors.Colormap` instance for
            scalar fields.
        colormap : str, Colormap, or None, optional
            Long alias for ``cmap`` specifying the colormap.
        colors : sequence of str or None, optional
            Explicit list of colors constructing a discrete colormap.
        cmap_kw : dict of str to Any or None, optional
            Keyword arguments forwarded to :class:`~plotato.colors.Colormap`.
        sequential : bool, default False
            Force sequential colormap auto-selection.
        cyclic : bool, default False
            Force cyclic colormap auto-selection.
        diverging : bool or None, optional
            Force diverging colormap selection (auto-enabled when data spans
            zero unless overridden).
        qualitative : bool, default False
            Force qualitative/categorical colormap auto-selection.
        vmin : float or None, optional
            Lower data bound for scalar color normalization.
        vmax : float or None, optional
            Upper data bound for scalar color normalization.
        vcenter : float or None, optional
            Diverging midpoint value for two-slope normalization.
        norm : Normalize, str, or None, optional
            Color normalizer instance or name (e.g. ``'log'``, ``LogNorm``,
            ``TwoSlopeNorm``).
        norm_kw : dict of str to Any or None, optional
            Keyword arguments forwarded when constructing a named ``norm``.
        levels : int, sequence of float, or None, optional
            Discrete level count or explicit monotonic level boundaries.
        values : sequence of float or None, optional
            UltraPlot alias for discrete color level centers.
        discrete : bool or None, optional
            Whether to quantize colors into discrete bands.
        robust : bool, float, or tuple of (float, float) or None, optional
            Derive color limits from robust percentiles (2nd-98th when ``True``)
            to resist outliers.
        symmetric : bool, default False
            Center color limits symmetrically around zero or ``vcenter``.
        positive : bool, default False
            Constrain auto-computed color limits to non-negative values.
        negative : bool, default False
            Constrain auto-computed color limits to non-positive values.
        nozero : bool, default False
            Exclude ``0`` from auto-generated discrete levels.
        extend : {'neither', 'min', 'max', 'both'} or None, optional
            Out-of-range colorbar extension arrows.
        extent : sequence of 4 float or None, optional
            Bounding box ``(xmin, xmax, ymin, ymax)`` in data coordinates.
        origin : {'upper', 'lower'}, default 'upper'
            Place row index ``0`` at the top (``'upper'``) or bottom
            (``'lower'``) edge of the image.
        origin_lower : bool or None, optional
            Boolean shortcut overriding ``origin`` (``True`` sets ``'lower'``).
        interpolation : {'nearest', 'bilinear'}, default 'nearest'
            Resampling filter applied when scaling raster pixels.
        slices : sequence of (str or int) or None, optional
            Optional slice selectors reducing higher-dimensional arrays to 2D.
        transform : Transform or str or None, optional
            Coordinate transform (e.g. geo CRS) applied to image bounds.
        inbounds : bool or None, optional
            Restrict color auto-scaling to pixels inside explicit axes limits.
        autoformat : bool, default True
            Automatically apply xarray/DataFrame axis labels and tick metadata.
        alpha : float, default 1.0
            Image opacity in ``[0, 1]``.
        label : str or None, optional
            Optional series label.
        labels : bool, str, or None, optional
            Draw numeric cell value text overlays (``True`` or format string).
        labels_kw : mapping of str to Any or None, optional
            Extra styling arguments for cell text labels (e.g. ``fontsize``).
        zorder : int or None, optional
            Drawing order relative to other artists.
        colorbar : bool, str, or None, optional
            If truthy (or location string like ``'r'``), attach a colorbar.
        colorbar_kw : dict of str to Any or None, optional
            Keyword arguments forwarded to ``self.colorbar()``.
        legend : bool, str, or None, optional
            If truthy (or location string like ``'ur'``), attach an axes legend.
        legend_kw : dict of str to Any or None, optional
            Keyword arguments forwarded to ``self.legend()``.
        **extra_kwargs : Any
            Additional image rendering keyword arguments.

        Returns
        -------
        Mappable
            Color-mapped handle usable with ``ax.colorbar(m)`` or
            ``fig.colorbar(m)``.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> x = np.linspace(-3.0, 3.0, 64)
        >>> y = np.linspace(-3.0, 3.0, 64)
        >>> X, Y = np.meshgrid(x, y)
        >>> img = np.exp(-0.4 * (X ** 2 + Y ** 2)) * np.cos(2.0 * X)
        >>> fig, ax = plt.subplots(refwidth=3.8, refheight=3.4)
        >>> m = ax.imshow(img, cmap="magma", origin="lower", extent=(-3.0, 3.0, -3.0, 3.0), colorbar="r",
        ...               colorbar_kw={"label": "Intensity ($I$)"})
        >>> ax.format(xlabel="Position ($x$, mm)", ylabel="Position ($y$, mm)")
        >>> fig.save("imshow_interference.svg")
        """
        src_obj = X if X is not None else z
        if data is not None and isinstance(src_obj, str):
            src_obj = data[src_obj]
        auto_cbar_label: str | None = None
        x_coord_im: np.ndarray | None = None
        y_coord_im: np.ndarray | None = None
        autoformat_im = bool(extra_kwargs.pop("autoformat", True))
        if _is_duck_xarray_dataarray(src_obj):
            da_im = src_obj
            dims_im = tuple(getattr(da_im, "dims", ()))
            coords_im = getattr(da_im, "coords", {})
            if autoformat_im:
                auto_cbar_label = _format_xarray_label(da_im)
            if len(dims_im) >= 2:
                dim_y_im, dim_x_im = dims_im[0], dims_im[1]
                if autoformat_im:
                    xl_im = (
                        _format_xarray_label(
                            coords_im[dim_x_im], fallback=str(dim_x_im)
                        )
                        if dim_x_im in coords_im
                        else str(dim_x_im)
                    )
                    yl_im = (
                        _format_xarray_label(
                            coords_im[dim_y_im], fallback=str(dim_y_im)
                        )
                        if dim_y_im in coords_im
                        else str(dim_y_im)
                    )
                    self._apply_autoformat_labels(xl_im, yl_im)
                if dim_x_im in coords_im:
                    cx_raw = np.asarray(
                        getattr(coords_im[dim_x_im], "values", coords_im[dim_x_im])
                    ).ravel()
                    if cx_raw.dtype.kind in "iuf" and cx_raw.size >= 2:
                        x_coord_im = cx_raw.astype(np.float64)
                if dim_y_im in coords_im:
                    cy_raw = np.asarray(
                        getattr(coords_im[dim_y_im], "values", coords_im[dim_y_im])
                    ).ravel()
                    if cy_raw.dtype.kind in "iuf" and cy_raw.size >= 2:
                        y_coord_im = cy_raw.astype(np.float64)
            src_obj = da_im.values
        arr = np.asarray(src_obj, dtype=np.float64)
        if slices is not None:
            arr = _slice_nd_plane(arr, slices)
        if arr.ndim != 2:
            raise ValueError(
                f"imshow() expects a 2D array (or ND array with slices=), got {arr.ndim}D"
            )
        orig_low = (
            bool(origin_lower)
            if origin_lower is not None
            else str(origin).strip().lower() == "lower"
        )
        nrows_im, ncols_im = arr.shape
        ext = [float(v) for v in extent] if extent is not None else None
        if ext is None and x_coord_im is not None and y_coord_im is not None:
            x_inc = x_coord_im
            y_inc = y_coord_im
            if x_inc[0] > x_inc[-1]:
                arr = arr[:, ::-1]
                x_inc = x_inc[::-1]
            if y_inc[0] > y_inc[-1]:
                arr = arr[::-1, :]
                y_inc = y_inc[::-1]
            ext = [
                float(x_inc[0]),
                float(x_inc[-1]),
                float(y_inc[0]),
                float(y_inc[-1]),
            ]
            if origin_lower is None and str(origin).strip().lower() == "upper":
                orig_low = True
        if autoformat_im and (x_coord_im is not None or y_coord_im is not None):
            self._maybe_auto_reverse(x_arr=x_coord_im, y_arr=y_coord_im)
        is_geo_ax = self._is_geo_projection()
        if _is_wcs_transform(transform):
            src = arr if orig_low else arr[::-1, :]
            if ext is not None and len(ext) == 4:
                x_1d = np.linspace(ext[0], ext[1], src.shape[1])
                y_1d = np.linspace(ext[2], ext[3], src.shape[0])
            else:
                x_1d = None
                y_1d = None
            px_1d, py_1d, arr = _reproject_wcs_2d_grid(self, x_1d, y_1d, src, transform)
            ext = [float(px_1d[0]), float(px_1d[-1]), float(py_1d[0]), float(py_1d[-1])]
            orig_low = True
        elif is_geo_ax:
            # On GeoAxes, Rust defaults extent=None to global [-180, 180, -90, 90].
            # Match Cartopy/UltraPlot: respect extent and transform so small arrays aren't stretched globally.
            if ext is None:
                geo_kind, geo_lonlim, geo_latlim = self._geo_projection_info()
                is_cyl = geo_kind in (
                    "equirectangular",
                    "platecarree",
                    "cyl",
                    "cylindrical",
                )
                if transform is not None:
                    t_name = f"{type(transform).__name__} {transform}".lower()
                    is_t_platecarree = (
                        ("platecarree" in t_name)
                        or ("cyl" in t_name)
                        or ("equirectangular" in t_name)
                    )
                    if is_t_platecarree and not is_cyl:
                        ext = [-180.0, 180.0, -90.0, 90.0]
                    elif not is_t_platecarree and not is_cyl:
                        # Projected CRS meters (e.g. transform=ax.projection on LCC): pixel coords are tiny in degrees
                        ext = [-0.001, 0.001, -0.001, 0.001]
                    else:
                        ext = [-0.5, float(ncols_im) - 0.5, -0.5, float(nrows_im) - 0.5]
                else:
                    if self._is_inset and geo_lonlim is None and geo_latlim is None:
                        # Let the renderer use the full map for an unreferenced
                        # inset raster. Pixel indices are not lon/lat bounds.
                        ext = None
                    elif is_cyl:
                        ext = [-0.5, float(ncols_im) - 0.5, -0.5, float(nrows_im) - 0.5]
                    elif geo_lonlim is not None and geo_latlim is not None:
                        ext = [
                            geo_lonlim[0],
                            geo_lonlim[1],
                            geo_latlim[0],
                            geo_latlim[1],
                        ]
                    else:
                        ext = [-0.5, float(ncols_im) - 0.5, -0.5, float(nrows_im) - 0.5]
        else:
            # CartesianAxes imshow: default origin='upper' inverts y-axis (0 at top, nrows-1 at bottom)
            # and sets equal aspect unless explicitly overridden.
            if not orig_low:
                if ext is None:
                    ext = [-0.5, float(ncols_im) - 0.5, float(nrows_im) - 0.5, -0.5]
                    if not self._user_ylim and not self._user_invert_y:
                        self._invert_y = True
                        self._handle.format_axes(self._id, invert_y=True)
                elif len(ext) == 4 and ext[2] > ext[3]:
                    if not self._user_ylim and not self._user_invert_y:
                        self._invert_y = True
                        self._handle.format_axes(self._id, invert_y=True)
            req_aspect = extra_kwargs.get("aspect", None)
            if req_aspect is not None:
                self._handle.format_axes(self._id, aspect=req_aspect)
            elif not self._user_aspect and not self._wcs_frame:
                self._handle.format_axes(self._id, aspect=1.0)

        # inbounds=True: compute auto vmin/vmax from the visible slice inside xlim/ylim
        arr_for_style = arr
        eff_inbounds = bool(inbounds) if inbounds is not None else False
        if eff_inbounds and not is_geo_ax and (self._user_xlim or self._user_ylim):
            ex0, ex1, ey0, ey1 = (
                ext
                if (ext is not None and len(ext) == 4)
                else [-0.5, float(ncols_im) - 0.5, -0.5, float(nrows_im) - 0.5]
            )
            xc = np.linspace(ex0, ex1, ncols_im)
            yc = np.linspace(ey0, ey1, nrows_im)
            xmask = np.ones(ncols_im, dtype=bool)
            ymask = np.ones(nrows_im, dtype=bool)
            if self._user_xlim:
                xlo, xhi = self.get_xlim()
                xmask = (xc >= min(xlo, xhi)) & (xc <= max(xlo, xhi))
            if self._user_ylim:
                ylo, yhi = self.get_ylim()
                ymask = (yc >= min(ylo, yhi)) & (yc <= max(ylo, yhi))
            if np.any(xmask) and np.any(ymask):
                arr_for_style = arr[np.ix_(ymask, xmask)]

        mappable = self._resolve_2d_style(
            arr_for_style,
            cmap=cmap,
            colormap=colormap,
            colors=colors,
            cmap_kw=cmap_kw,
            sequential=sequential,
            cyclic=cyclic,
            diverging=diverging,
            qualitative=qualitative,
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
        if auto_cbar_label is not None:
            mappable.cbar_label = auto_cbar_label
        arr = np.ascontiguousarray(arr, dtype=np.float64)
        self._handle.add_image(
            self._id,
            arr,
            extent=ext,
            colormap=mappable.colormap,
            vmin=mappable.vmin,
            vmax=mappable.vmax,
            origin_lower=orig_low,
            interpolation=interpolation,
            alpha=float(alpha),
            label=label,
            zorder=zorder,
        )
        if labels:
            eff_ext = (
                ext
                if (ext is not None and len(ext) == 4)
                else [-0.5, float(ncols_im) - 0.5, -0.5, float(nrows_im) - 0.5]
            )
            ex0, ex1, ey0, ey1 = eff_ext
            x_centers = ex0 + (np.arange(ncols_im, dtype=np.float64) + 0.5) * (
                ex1 - ex0
            ) / float(max(1, ncols_im))
            if orig_low:
                y_centers = ey0 + (np.arange(nrows_im, dtype=np.float64) + 0.5) * (
                    ey1 - ey0
                ) / float(max(1, nrows_im))
            else:
                y_centers = ey1 + (np.arange(nrows_im, dtype=np.float64) + 0.5) * (
                    ey0 - ey1
                ) / float(max(1, nrows_im))
            self._annotate_2d_cells(
                arr,
                x_centers,
                y_centers,
                mappable,
                alpha=float(alpha),
                labels=labels,
                labels_kw=labels_kw,
            )
        self._maybe_add_guides(
            mappable,
            colorbar=colorbar,
            colorbar_kw=colorbar_kw,
            legend=legend,
            legend_kw=legend_kw,
        )
        return mappable

    def pcolormesh(
        self,
        *args: Any,
        x: Any = None,
        y: Any = None,
        z: Any = None,
        data: Any = None,
        transpose: bool = False,
        cmap: Any = None,
        colormap: Any = None,
        colors: Any = None,
        cmap_kw: dict[str, Any] | None = None,
        sequential: bool = False,
        cyclic: bool = False,
        diverging: bool | None = None,
        qualitative: bool = False,
        vmin: float | None = None,
        vmax: float | None = None,
        vcenter: float | None = None,
        norm: Any = None,
        norm_kw: dict[str, Any] | None = None,
        levels: Any = None,
        values: Any = None,
        discrete: bool | None = None,
        robust: bool | float | tuple[float, float] | None = None,
        symmetric: bool = False,
        positive: bool = False,
        negative: bool = False,
        nozero: bool = False,
        extend: str | None = None,
        globe: bool = False,
        slices: Sequence[str | int] | None = None,
        transform: Any = None,
        inbounds: bool | None = None,
        autoformat: bool = True,
        alpha: float | None = 1.0,
        edgecolor: Any = None,
        edgecolors: Any = None,
        ec: Any = None,
        linewidth: float | None = None,
        linewidths: float | None = None,
        lw: float | None = None,
        label: str | None = None,
        labels: Any = None,
        labels_kw: Mapping[str, Any] | None = None,
        zorder: int | None = None,
        colorbar: Any = None,
        colorbar_kw: dict[str, Any] | None = None,
        legend: Any = None,
        legend_kw: dict[str, Any] | None = None,
        **extra_kwargs: Any,
    ) -> Mappable:
        r"""Plot a 2D pseudocolor quadrilateral mesh on rectilinear or curvilinear coordinates.

        Supports both 1D rectilinear edges/centers and 2D curvilinear coordinate
        arrays ``(lon2d, lat2d)`` such as rotated-pole CORDEX or tripolar ocean
        grids, with automatic dateline-jump culling and degenerate-cell
        filtering on geographic axes.

        Parameters
        ----------
        *args : Any
            Positional ``(Z,)`` or ``(X, Y, Z)`` coordinates and 2D scalar
            field. ``X`` and ``Y`` may be 1D vectors or 2D curvilinear arrays
            matching ``Z.shape`` (centers) or ``(nrows + 1, ncols + 1)``
            (corners).
        x : 1D or 2D array-like, str, or None, optional
            Horizontal coordinate grid or key name in ``data``.
        y : 1D or 2D array-like, str, or None, optional
            Vertical coordinate grid or key name in ``data``.
        z : 2D array-like, str, or None, optional
            2D scalar field array or variable name in ``data``.
        data : Dataset, DataFrame, or mapping of str to array-like, optional
            Container resolving string keys for ``x``, ``y``, and ``z``.
        transpose : bool, default False
            If ``True``, transpose ``Z`` before rendering.
        cmap : str, Colormap, or None, optional
            Colormap name or :class:`~plotato.colors.Colormap` instance.
        colormap : str, Colormap, or None, optional
            Long alias for ``cmap`` specifying the colormap.
        colors : sequence of str or None, optional
            Explicit color sequence defining discrete quad colors.
        cmap_kw : dict of str to Any or None, optional
            Keyword arguments forwarded to :class:`~plotato.colors.Colormap`.
        sequential : bool, default False
            Force sequential colormap selection.
        cyclic : bool, default False
            Force cyclic colormap selection.
        diverging : bool or None, optional
            Force or disable diverging colormap selection.
        qualitative : bool, default False
            Force qualitative colormap selection.
        vmin : float or None, optional
            Lower normalization bound for scalar values.
        vmax : float or None, optional
            Upper normalization bound for scalar values.
        vcenter : float or None, optional
            Diverging center value for two-slope color normalization.
        norm : Normalize, str, or None, optional
            Color normalizer instance or name (e.g. ``'log'``, ``LogNorm``).
        norm_kw : dict of str to Any or None, optional
            Keyword arguments forwarded when constructing a named ``norm``.
        levels : int, sequence of float, or None, optional
            Discrete level count or explicit monotonic bin edges.
        values : sequence of float or None, optional
            UltraPlot alias for discrete color level centers.
        discrete : bool or None, optional
            Whether to use discrete binned colormap lookup.
        robust : bool, float, or tuple of (float, float) or None, optional
            Compute color limits from robust percentiles instead of raw min/max.
        symmetric : bool, default False
            Center color limits symmetrically around zero or ``vcenter``.
        positive : bool, default False
            Constrain auto-computed color limits to non-negative values.
        negative : bool, default False
            Constrain auto-computed color limits to non-positive values.
        nozero : bool, default False
            Exclude zero from automatically generated discrete levels.
        extend : {'neither', 'min', 'max', 'both'} or None, optional
            Out-of-range colorbar extension arrows.
        globe : bool, default False
            Ensure cyclic longitudinal wrap-around on global geographic grids.
        slices : sequence of (str or int) or None, optional
            Optional slice selectors reducing ND arrays to 2D.
        transform : Transform or str or None, optional
            Source coordinate reference system or transform for ``(X, Y)``.
        inbounds : bool or None, optional
            Restrict color auto-scaling to cells inside explicit axes bounds.
        autoformat : bool, default True
            Automatically apply xarray/DataFrame labels and units.
        alpha : float or None, default 1.0
            Quad fill opacity in ``[0, 1]``.
        edgecolor : str or None, optional
            Optional grid cell outline color (overridden by ``edgecolors``/``ec``).
        edgecolors : str or None, optional
            Matplotlib plural alias for ``edgecolor`` specifying quad outlines.
        ec : str or None, optional
            Short alias for ``edgecolor`` specifying quad border color.
        linewidth : float or None, optional
            Cell outline stroke width in points.
        linewidths : float or None, optional
            Matplotlib plural alias for ``linewidth`` in points.
        lw : float or None, optional
            Short alias for ``linewidth`` in points.
        label : str or None, optional
            Optional series label.
        labels : bool, str, or None, optional
            Overlay formatted numeric values inside mesh cells.
        labels_kw : mapping of str to Any or None, optional
            Styling keyword arguments for cell labels.
        zorder : int or None, optional
            Drawing order relative to other artists.
        colorbar : bool, str, or None, optional
            If truthy (or location string like ``'r'``), attach a colorbar.
        colorbar_kw : dict of str to Any or None, optional
            Keyword arguments forwarded to ``self.colorbar()``.
        legend : bool, str, or None, optional
            If truthy (or location string like ``'ur'``), attach an axes legend.
        legend_kw : dict of str to Any or None, optional
            Keyword arguments forwarded to ``self.legend()``.
        **extra_kwargs : Any
            Additional quad mesh styling keyword arguments.

        Returns
        -------
        Mappable
            Color-mapped handle usable with ``ax.colorbar(m)`` or
            ``fig.colorbar(m)``.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> x = np.linspace(-2.5, 2.5, 45)
        >>> y = np.linspace(-2.0, 2.0, 38)
        >>> X, Y = np.meshgrid(x, y)
        >>> Z = np.sin(X) * np.cos(1.2 * Y)
        >>> fig, ax = plt.subplots(refwidth=4.2, refheight=3.2)
        >>> m = ax.pcolormesh(X, Y, Z, cmap="RdBu_r", symmetric=True, colorbar="r",
        ...                   colorbar_kw={"label": "Anomaly ($\\psi$)"})
        >>> ax.format(xlabel="Zonal ($x$, km)", ylabel="Meridional ($y$, km)")
        >>> fig.save("pcolormesh_anomaly.svg")
        """
        _mode_count = sum(bool(f) for f in (sequential, cyclic, diverging, qualitative))
        if _mode_count > 1:
            import warnings as _warnings

            _warnings.warn(
                "Conflicting colormap mode flags (sequential/diverging/cyclic/qualitative); using first active mode.",
                UserWarning,
                stacklevel=2,
            )
        if qualitative and discrete is False:
            import warnings as _warnings

            _warnings.warn(
                "Ignoring discrete=False with qualitative=True.",
                UserWarning,
                stacklevel=2,
            )
        eff_args = list(args)
        if not eff_args and z is not None:
            if x is not None and y is not None:
                eff_args = [x, y, z]
            else:
                eff_args = [z]
        if data is not None:
            eff_args = [data[a] if isinstance(a, str) else a for a in eff_args]

        auto_cbar_label_pm: str | None = None
        is_curvilinear = False
        if len(eff_args) == 1:
            z_src = eff_args[0]
            x_coord_arr = None
            y_coord_arr = None
            curv_x2d = None
            curv_y2d = None
            if _is_duck_xarray_dataarray(z_src):
                da = z_src
                dims = tuple(getattr(da, "dims", ()))
                coords = getattr(da, "coords", {})
                if autoformat:
                    auto_cbar_label_pm = _format_xarray_label(da)
                z_arr = np.asarray(da.values, dtype=np.float64)
                if transpose:
                    z_arr = z_arr.T
                    dims = tuple(reversed(dims))
                if len(dims) >= 2:
                    if dims[1] in coords:
                        x_coord_arr = np.asarray(
                            getattr(coords[dims[1]], "values", coords[dims[1]]),
                            dtype=np.float64,
                        ).ravel()
                    if dims[0] in coords:
                        y_coord_arr = np.asarray(
                            getattr(coords[dims[0]], "values", coords[dims[0]]),
                            dtype=np.float64,
                        ).ravel()
                    # Detect 2D curvilinear auxiliary lon/lat coordinates (e.g. CORDEX/NEMO)
                    if self._is_geo_projection():
                        lon_key = next(
                            (
                                k
                                for k in (
                                    "lon",
                                    "longitude",
                                    "lon2d",
                                    "nav_lon",
                                    "TLONG",
                                )
                                if k in coords
                            ),
                            None,
                        )
                        lat_key = next(
                            (
                                k
                                for k in ("lat", "latitude", "lat2d", "nav_lat", "TLAT")
                                if k in coords
                            ),
                            None,
                        )
                        if lon_key is not None and lat_key is not None:
                            lx = np.asarray(
                                getattr(coords[lon_key], "values", coords[lon_key]),
                                dtype=np.float64,
                            )
                            ly = np.asarray(
                                getattr(coords[lat_key], "values", coords[lat_key]),
                                dtype=np.float64,
                            )
                            if transpose and lx.ndim == 2 and ly.ndim == 2:
                                lx = lx.T
                                ly = ly.T
                            nr_z, nc_z = z_arr.shape[:2]
                            if (
                                lx.ndim == 2
                                and ly.ndim == 2
                                and lx.shape == ly.shape
                                and lx.shape
                                in (
                                    (nr_z, nc_z),
                                    (nr_z + 1, nc_z + 1),
                                )
                            ):
                                curv_x2d = lx
                                curv_y2d = ly
                    if autoformat:
                        xl = (
                            _format_xarray_label(coords[dims[1]], fallback=str(dims[1]))
                            if dims[1] in coords
                            else str(dims[1])
                        )
                        yl = (
                            _format_xarray_label(coords[dims[0]], fallback=str(dims[0]))
                            if dims[0] in coords
                            else str(dims[0])
                        )
                        self._apply_autoformat_labels(xl, yl)
                        if curv_x2d is None:
                            self._maybe_auto_reverse(
                                x_arr=x_coord_arr, y_arr=y_coord_arr
                            )
                z = z_arr
            else:
                z = np.asarray(z_src, dtype=np.float64)
                if transpose:
                    z = z.T
            if slices is not None:
                z = _slice_nd_plane(z, slices)
            if curv_x2d is not None and curv_y2d is not None:
                is_curvilinear = True
                x_edges = curv_x2d
                y_edges = curv_y2d
            elif _is_wcs_transform(transform):
                px_1d, py_1d, z = _reproject_wcs_2d_grid(
                    self, x_coord_arr, y_coord_arr, z, transform
                )
                x_edges = _centers_to_edges(px_1d)
                y_edges = _centers_to_edges(py_1d)
            else:
                nrows, ncols = z.shape
                if x_coord_arr is not None and x_coord_arr.size in (ncols, ncols + 1):
                    x_edges = (
                        _centers_to_edges(x_coord_arr)
                        if x_coord_arr.size == ncols
                        else x_coord_arr
                    )
                else:
                    x_edges = np.arange(ncols + 1, dtype=np.float64) - 0.5
                if y_coord_arr is not None and y_coord_arr.size in (nrows, nrows + 1):
                    y_edges = (
                        _centers_to_edges(y_coord_arr)
                        if y_coord_arr.size == nrows
                        else y_coord_arr
                    )
                else:
                    y_edges = np.arange(nrows + 1, dtype=np.float64) - 0.5
        elif len(eff_args) == 3:
            x_raw = np.asarray(
                eff_args[0].values
                if _is_duck_xarray_dataarray(eff_args[0])
                else eff_args[0],
                dtype=np.float64,
            )
            y_raw = np.asarray(
                eff_args[1].values
                if _is_duck_xarray_dataarray(eff_args[1])
                else eff_args[1],
                dtype=np.float64,
            )
            if autoformat and _is_duck_xarray_dataarray(eff_args[2]):
                auto_cbar_label_pm = _format_xarray_label(eff_args[2])
            z = np.asarray(
                eff_args[2].values
                if _is_duck_xarray_dataarray(eff_args[2])
                else eff_args[2],
                dtype=np.float64,
            )
            if transpose:
                if x_raw.ndim == 2 and y_raw.ndim == 2 and x_raw.shape == y_raw.shape:
                    x_raw = x_raw.T
                    y_raw = y_raw.T
                z = z.T
            if slices is not None:
                z = _slice_nd_plane(z, slices)
            nrows, ncols = z.shape

            use_curvilinear_2d = False
            if x_raw.ndim == 2 and y_raw.ndim == 2 and not _is_wcs_transform(transform):
                valid_2d_shapes = x_raw.shape == y_raw.shape and x_raw.shape in (
                    (nrows, ncols),
                    (nrows + 1, ncols + 1),
                )
                if valid_2d_shapes:
                    is_sep = (
                        x_raw.shape[0] >= 1
                        and x_raw.shape[1] >= 1
                        and bool(
                            np.allclose(
                                x_raw,
                                x_raw[0:1, :],
                                rtol=0.0,
                                atol=1e-12,
                                equal_nan=True,
                            )
                        )
                        and bool(
                            np.allclose(
                                y_raw,
                                y_raw[:, 0:1],
                                rtol=0.0,
                                atol=1e-12,
                                equal_nan=True,
                            )
                        )
                    )
                    if not is_sep:
                        use_curvilinear_2d = True

            if use_curvilinear_2d:
                is_curvilinear = True
                x_edges = x_raw
                y_edges = y_raw
            else:
                x_1d = x_raw[0, :] if x_raw.ndim == 2 else x_raw
                y_1d = y_raw[:, 0] if y_raw.ndim == 2 else y_raw
                if _is_wcs_transform(transform):
                    px_1d, py_1d, z = _reproject_wcs_2d_grid(
                        self, x_1d, y_1d, z, transform
                    )
                    x_edges = _centers_to_edges(px_1d)
                    y_edges = _centers_to_edges(py_1d)
                else:
                    if autoformat:
                        self._maybe_auto_reverse(x_arr=x_1d, y_arr=y_1d)
                    if globe:
                        x_1d, y_1d, z = _wrap_globe_grid(x_1d, y_1d, z)
                        nrows, ncols = z.shape
                    x_edges = _centers_to_edges(x_1d) if x_1d.size == ncols else x_1d
                    y_edges = _centers_to_edges(y_1d) if y_1d.size == nrows else y_1d
                    # Keep QuadMesh edges ascending for Rust while preserving data alignment
                    if x_edges.size >= 2 and float(x_edges[0]) > float(x_edges[-1]):
                        x_edges = x_edges[::-1].copy()
                        z = z[:, ::-1].copy()
                    if y_edges.size >= 2 and float(y_edges[0]) > float(y_edges[-1]):
                        y_edges = y_edges[::-1].copy()
                        z = z[::-1, :].copy()
                    if globe:
                        x_edges = np.clip(x_edges, -180.0, 180.0)
                        y_edges = np.clip(y_edges, -90.0, 90.0)
        else:
            raise TypeError("pcolormesh() expects (Z,) or (X, Y, Z)")

        # inbounds=True: compute auto vmin/vmax from cells inside current xlim/ylim
        z_for_style = z
        eff_inbounds = bool(inbounds) if inbounds is not None else False
        if eff_inbounds and (self._user_xlim or self._user_ylim):
            if is_curvilinear:
                if x_edges.shape == z.shape:
                    xc2, yc2 = x_edges, y_edges
                else:
                    xc2 = 0.25 * (
                        x_edges[:-1, :-1]
                        + x_edges[:-1, 1:]
                        + x_edges[1:, :-1]
                        + x_edges[1:, 1:]
                    )
                    yc2 = 0.25 * (
                        y_edges[:-1, :-1]
                        + y_edges[:-1, 1:]
                        + y_edges[1:, :-1]
                        + y_edges[1:, 1:]
                    )
                mask2 = np.ones(z.shape, dtype=bool)
                if self._user_xlim:
                    xlo, xhi = self.get_xlim()
                    mask2 &= (xc2 >= min(xlo, xhi)) & (xc2 <= max(xlo, xhi))
                if self._user_ylim:
                    ylo, yhi = self.get_ylim()
                    mask2 &= (yc2 >= min(ylo, yhi)) & (yc2 <= max(ylo, yhi))
                if np.any(mask2):
                    z_for_style = z[mask2]
            else:
                xc = 0.5 * (x_edges[:-1] + x_edges[1:])
                yc = 0.5 * (y_edges[:-1] + y_edges[1:])
                xmask = np.ones(xc.size, dtype=bool)
                ymask = np.ones(yc.size, dtype=bool)
                if self._user_xlim:
                    xlo, xhi = self.get_xlim()
                    xmask = (xc >= min(xlo, xhi)) & (xc <= max(xlo, xhi))
                if self._user_ylim:
                    ylo, yhi = self.get_ylim()
                    ymask = (yc >= min(ylo, yhi)) & (yc <= max(ylo, yhi))
                if np.any(xmask) and np.any(ymask):
                    z_for_style = z[np.ix_(ymask, xmask)]

        mappable = self._resolve_2d_style(
            z_for_style,
            cmap=cmap,
            colormap=colormap,
            colors=colors,
            cmap_kw=cmap_kw,
            sequential=sequential,
            cyclic=cyclic,
            diverging=diverging,
            qualitative=qualitative,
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
            default_discrete=True,
        )
        if auto_cbar_label_pm is not None:
            mappable.cbar_label = auto_cbar_label_pm
        x_edges = np.ascontiguousarray(x_edges, dtype=np.float64)
        y_edges = np.ascontiguousarray(y_edges, dtype=np.float64)
        z = np.ascontiguousarray(z, dtype=np.float64)
        raw_ec = (
            edgecolor
            if edgecolor is not None
            else (edgecolors if edgecolors is not None else ec)
        )
        resolved_ec: str | None = None
        if raw_ec is not None:
            if isinstance(raw_ec, str):
                s_ec = raw_ec.strip()
                if s_ec and s_ec.lower() not in ("none", "transparent", "face"):
                    resolved_ec = _coerce_single_color(s_ec) or s_ec
            else:
                resolved_ec = _coerce_single_color(raw_ec)
                if resolved_ec is not None and resolved_ec.strip().lower() in (
                    "none",
                    "transparent",
                ):
                    resolved_ec = None
        raw_lw = (
            linewidth
            if linewidth is not None
            else (linewidths if linewidths is not None else lw)
        )
        resolved_lw: float | None = None
        if raw_lw is not None:
            if isinstance(raw_lw, (list, tuple, np.ndarray)):
                arr_lw = np.asarray(raw_lw, dtype=np.float64).ravel()
                if arr_lw.size > 0 and np.isfinite(arr_lw[0]):
                    resolved_lw = float(arr_lw[0])
            else:
                resolved_lw = float(raw_lw)
        self._handle.add_quadmesh(
            self._id,
            x_edges,
            y_edges,
            z,
            colormap=mappable.colormap,
            vmin=mappable.vmin,
            vmax=mappable.vmax,
            alpha=1.0 if alpha is None else float(alpha),
            edgecolor=resolved_ec,
            linewidth=resolved_lw,
            label=label,
            zorder=zorder,
        )
        self.collections.append(mappable)
        if labels and not is_curvilinear:
            x_centers = 0.5 * (x_edges[:-1] + x_edges[1:])
            y_centers = 0.5 * (y_edges[:-1] + y_edges[1:])
            self._annotate_2d_cells(
                z,
                x_centers,
                y_centers,
                mappable,
                alpha=1.0 if alpha is None else float(alpha),
                labels=labels,
                labels_kw=labels_kw,
            )
        self._maybe_add_guides(
            mappable,
            colorbar=colorbar,
            colorbar_kw=colorbar_kw,
            legend=legend,
            legend_kw=legend_kw,
        )
        return mappable

    pcolor = pcolormesh

    pcolorfast = pcolormesh

    def _contour_impl(
        self,
        args: tuple[Any, ...],
        filled: bool,
        levels: Any,
        cmap: Any,
        colormap: Any,
        cmap_kw: dict[str, Any] | None,
        vmin: float | None,
        vmax: float | None,
        vcenter: float | None,
        norm: Any,
        norm_kw: dict[str, Any] | None,
        values: Any,
        discrete: bool | None,
        robust: bool | float | tuple[float, float] | None,
        symmetric: bool,
        positive: bool,
        negative: bool,
        nozero: bool,
        extend: str | None,
        linewidth: float,
        alpha: float,
        label: str | None,
        zorder: int | None,
        colorbar: Any,
        colorbar_kw: dict[str, Any] | None,
        legend: Any,
        legend_kw: dict[str, Any] | None,
        slices: Sequence[str | int] | None = None,
        transform: Any = None,
        cbar_label: str | None = None,
        autoformat: bool = True,
        linestyles: list[str] | None = None,
    ) -> Mappable:
        if len(args) == 1:
            z = np.asarray(args[0], dtype=np.float64)
            if slices is not None:
                z = _slice_nd_plane(z, slices)
            if _is_wcs_transform(transform):
                x, y, z = _reproject_wcs_2d_grid(self, None, None, z, transform)
            else:
                nrows, ncols = z.shape
                x = np.arange(ncols, dtype=np.float64)
                y = np.arange(nrows, dtype=np.float64)
        elif len(args) == 2:
            z = np.asarray(args[0], dtype=np.float64)
            if slices is not None:
                z = _slice_nd_plane(z, slices)
            if _is_wcs_transform(transform):
                x, y, z = _reproject_wcs_2d_grid(self, None, None, z, transform)
            else:
                nrows, ncols = z.shape
                x = np.arange(ncols, dtype=np.float64)
                y = np.arange(nrows, dtype=np.float64)
            if levels is None:
                levels = args[1]
        elif len(args) == 3:
            x = np.asarray(args[0], dtype=np.float64)
            y = np.asarray(args[1], dtype=np.float64)
            z = np.asarray(args[2], dtype=np.float64)
            if slices is not None:
                z = _slice_nd_plane(z, slices)
            if _is_wcs_transform(transform):
                x_1d = x[0, :] if x.ndim == 2 else x
                y_1d = y[:, 0] if y.ndim == 2 else y
                x, y, z = _reproject_wcs_2d_grid(self, x_1d, y_1d, z, transform)
        elif len(args) == 4:
            x = np.asarray(args[0], dtype=np.float64)
            y = np.asarray(args[1], dtype=np.float64)
            z = np.asarray(args[2], dtype=np.float64)
            if slices is not None:
                z = _slice_nd_plane(z, slices)
            if _is_wcs_transform(transform):
                x_1d = x[0, :] if x.ndim == 2 else x
                y_1d = y[:, 0] if y.ndim == 2 else y
                x, y, z = _reproject_wcs_2d_grid(self, x_1d, y_1d, z, transform)
            if levels is None:
                levels = args[3]
        else:
            raise TypeError(
                "contour/contourf() expects (Z,), (X, Y, Z), or (X, Y, Z, levels)"
            )

        # Convert cell-edge coordinates (ncols+1 / nrows+1) to cell centers for contour/contourf
        if z.ndim == 2:
            nrows, ncols = z.shape
            if x.ndim == 1 and x.size == ncols + 1:
                x = 0.5 * (x[:-1] + x[1:])
            elif x.ndim == 2 and x.shape == (nrows + 1, ncols + 1):
                x = 0.25 * (x[:-1, :-1] + x[:-1, 1:] + x[1:, :-1] + x[1:, 1:])
            if y.ndim == 1 and y.size == nrows + 1:
                y = 0.5 * (y[:-1] + y[1:])
            elif y.ndim == 2 and y.shape == (nrows + 1, ncols + 1):
                y = 0.25 * (y[:-1, :-1] + y[:-1, 1:] + y[1:, :-1] + y[1:, 1:])
            if autoformat and not _is_wcs_transform(transform):
                x_1d_c = x[0, :] if x.ndim == 2 else x
                y_1d_c = y[:, 0] if y.ndim == 2 else y
                self._maybe_auto_reverse(x_arr=x_1d_c, y_arr=y_1d_c)

        mappable = self._resolve_2d_style(
            z,
            cmap=cmap,
            colormap=colormap,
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
            default_discrete=filled,
            preserve_existing_boundary_norm=(
                not filled and discrete is not True and norm is None
            ),
        )
        if cbar_label is not None:
            mappable.cbar_label = cbar_label
        eff_levels = mappable.levels if mappable.levels is not None else levels
        x = np.ascontiguousarray(x, dtype=np.float64)
        y = np.ascontiguousarray(y, dtype=np.float64)
        z = np.ascontiguousarray(z, dtype=np.float64)
        self._last_contour_data = (x, y, z, eff_levels)
        self._handle.add_contour(
            self._id,
            x,
            y,
            z,
            levels=eff_levels,
            filled=filled,
            colormap=mappable.colormap,
            vmin=mappable.vmin,
            vmax=mappable.vmax,
            linewidth=float(linewidth),
            alpha=1.0 if alpha is None else float(alpha),
            label=label,
            zorder=zorder,
            extend=mappable.extend,
            linestyles=linestyles,
        )
        self.collections.append(mappable)
        self._maybe_add_guides(
            mappable,
            colorbar=colorbar,
            colorbar_kw=colorbar_kw,
            legend=legend,
            legend_kw=legend_kw,
        )
        return mappable

    def _resolve_monochrome_contour_cmap(
        self,
        color: str | None,
        colors: Any,
        linestyles: Any,
    ) -> str | None:
        raw = color if color is not None else colors
        if raw is None:
            return None
        if isinstance(raw, (list, tuple)):
            if len(raw) == 0:
                return None
            raw = raw[0]
        from .colors import parse_color_rgba, rgba_to_hex

        rgba = parse_color_rgba(str(raw))
        hex_col = rgba_to_hex(rgba, include_alpha=False)
        ls_tok = str(linestyles).strip().lower() if linestyles is not None else ""
        neg_dash = ls_tok not in ("solid", "-", "none")
        prefix = "__mono_dash_" if neg_dash else "__mono_solid_"
        name = f"{prefix}{hex_col.lstrip('#')}"
        lut = np.empty((2, 4), dtype=np.uint8)
        lut[:, 0] = int(round(rgba[0] * 255))
        lut[:, 1] = int(round(rgba[1] * 255))
        lut[:, 2] = int(round(rgba[2] * 255))
        lut[:, 3] = int(round(rgba[3] * 255))
        self._handle.register_colormap(name, lut)
        return name

    def contour(
        self,
        *args: Any,
        z: Any = None,
        data: Any = None,
        levels: Any = None,
        values: Any = None,
        discrete: bool | None = None,
        cmap: Any = None,
        colormap: Any = None,
        cmap_kw: dict[str, Any] | None = None,
        color: str | None = None,
        colors: Any = None,
        sequential: bool = False,
        cyclic: bool = False,
        diverging: bool | None = None,
        qualitative: bool = False,
        linestyles: Any = None,
        vmin: float | None = None,
        vmax: float | None = None,
        vcenter: float | None = None,
        norm: Any = None,
        norm_kw: dict[str, Any] | None = None,
        robust: bool | float | tuple[float, float] | None = None,
        symmetric: bool = False,
        positive: bool = False,
        negative: bool = False,
        nozero: bool = False,
        extend: str | None = None,
        linewidths: float = 1.3,
        linewidth: float | None = None,
        lw: float | None = None,
        labels: bool = False,
        labels_kw: dict[str, Any] | None = None,
        inbounds: bool | None = None,
        autoformat: bool = True,
        slices: Sequence[str | int] | None = None,
        transform: Any = None,
        alpha: float = 1.0,
        label: str | None = None,
        zorder: int | None = None,
        colorbar: Any = None,
        colorbar_kw: dict[str, Any] | None = None,
        legend: Any = None,
        legend_kw: dict[str, Any] | None = None,
        **extra_kwargs: Any,
    ) -> Mappable:
        r"""Draw isoline contour lines for a 2D scalar field ``Z(X, Y)``.

        Computes marching-squares isolines at automatically chosen or explicit
        ``levels``, supporting single-color or colormapped lines, negative-dash
        styles, inline ``labels=True`` annotations, and colorbar attachment.

        Parameters
        ----------
        *args : Any
            Positional ``(Z,)`` or ``(X, Y, Z)`` grid coordinates and 2D scalar
            values (1D or 2D ``X``/``Y`` matching ``Z.shape``).
        z : 2D array-like, str, or None, optional
            2D scalar field array or variable name when ``data`` is passed.
        data : Dataset, DataFrame, or mapping of str to array-like, optional
            Container resolving string keys for ``z`` and coordinates.
        levels : int, sequence of float, or None, optional
            Number of automatically selected contour levels or explicit
            monotonically increasing threshold sequence.
        values : sequence of float or None, optional
            UltraPlot alias for explicit contour threshold levels.
        discrete : bool or None, optional
            Whether to bind discrete color bands to the returned mappable.
        cmap : str, Colormap, or None, optional
            Colormap mapping contour level values to stroke colors.
        colormap : str, Colormap, or None, optional
            Long alias for ``cmap`` specifying the colormap.
        cmap_kw : dict of str to Any or None, optional
            Keyword arguments forwarded to :class:`~plotato.colors.Colormap`.
        color : str or None, optional
            Uniform stroke color for all isolines (overrides ``cmap``).
        colors : str, sequence of str, or None, optional
            Single color or cycling per-level stroke colors.
        sequential : bool, default False
            Force sequential colormap auto-selection.
        cyclic : bool, default False
            Force cyclic colormap auto-selection.
        diverging : bool or None, optional
            Force or disable diverging colormap auto-selection.
        qualitative : bool, default False
            Force qualitative colormap auto-selection.
        linestyles : str, sequence of str, or None, optional
            Line dash style (e.g. ``'solid'``, ``'dashed'``) or per-level
            sequence of dash patterns.
        vmin : float or None, optional
            Lower normalization bound for contour coloring.
        vmax : float or None, optional
            Upper normalization bound for contour coloring.
        vcenter : float or None, optional
            Diverging center value for two-slope color normalization.
        norm : Normalize, str, or None, optional
            Color normalizer instance or name (e.g. ``'log'``, ``LogNorm``).
        norm_kw : dict of str to Any or None, optional
            Keyword arguments forwarded when building a named ``norm``.
        robust : bool, float, or tuple of (float, float) or None, optional
            Compute auto-level bounds from robust percentiles.
        symmetric : bool, default False
            Center auto-computed contour levels symmetrically around zero.
        positive : bool, default False
            Constrain auto-computed levels to positive values.
        negative : bool, default False
            Constrain auto-computed levels to negative values.
        nozero : bool, default False
            Omit the zero contour level when auto-generating levels.
        extend : {'neither', 'min', 'max', 'both'} or None, optional
            Colorbar extension arrow specification.
        linewidths : float, default 1.3
            Contour line stroke width in points.
        linewidth : float or None, optional
            Singular alias overriding ``linewidths`` in points.
        lw : float or None, optional
            Short alias overriding ``linewidths`` in points.
        labels : bool, default False
            If ``True``, automatically draw inline numeric contour labels via
            :meth:`clabel`.
        labels_kw : dict of str to Any or None, optional
            Extra keyword arguments forwarded to :meth:`clabel` when
            ``labels=True`` (e.g. ``fmt``, ``fontsize``, ``color``).
        inbounds : bool or None, optional
            Restrict level auto-ranging to grid points inside explicit axes
            bounds.
        autoformat : bool, default True
            Automatically apply xarray/DataFrame axis labels and units.
        slices : sequence of (str or int) or None, optional
            Optional slice selectors reducing ND arrays to 2D.
        transform : Transform or str or None, optional
            Source coordinate transform or geographic CRS.
        alpha : float, default 1.0
            Isoline stroke opacity in ``[0, 1]``.
        label : str or None, optional
            Optional legend label for the contour set.
        zorder : int or None, optional
            Drawing order relative to other artists.
        colorbar : bool, str, or None, optional
            If truthy (or location string like ``'r'``), attach a colorbar.
        colorbar_kw : dict of str to Any or None, optional
            Keyword arguments forwarded to ``self.colorbar()``.
        legend : bool, str, or None, optional
            If truthy (or location string like ``'ur'``), attach an axes legend.
        legend_kw : dict of str to Any or None, optional
            Keyword arguments forwarded to ``self.legend()``.
        **extra_kwargs : Any
            Additional contour styling keyword arguments.

        Returns
        -------
        Mappable
            Color-mapped contour handle usable with ``clabel(...)`` and
            ``colorbar(...)``.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> x = np.linspace(-3.0, 3.0, 56)
        >>> y = np.linspace(-3.0, 3.0, 56)
        >>> X, Y = np.meshgrid(x, y)
        >>> Z = np.exp(-0.35 * ((X - 0.8) ** 2 + Y ** 2)) - 0.7 * np.exp(-0.5 * ((X + 1.0) ** 2 + (Y - 0.6) ** 2))
        >>> fig, ax = plt.subplots(refwidth=4.0, refheight=3.4)
        >>> ax.contour(X, Y, Z, levels=9, cmap="coolwarm", linewidths=1.4, labels=True)
        >>> ax.format(xlabel="Coordinate ($x$, m)", ylabel="Coordinate ($y$, m)")
        >>> fig.save("contour_dipole.svg")
        """
        eff_args = list(args)
        if not eff_args and z is not None:
            eff_args = [z]
        if data is not None:
            eff_args = [data[a] if isinstance(a, str) else a for a in eff_args]
        auto_xlabel: str | None = None
        auto_ylabel: str | None = None
        auto_cbar_label_c: str | None = None
        if len(eff_args) in (1, 2) and _is_duck_xarray_dataarray(eff_args[0]):
            da0 = eff_args[0]
            dims0 = tuple(getattr(da0, "dims", ()))
            coords0 = getattr(da0, "coords", {})
            if autoformat:
                auto_cbar_label_c = _format_xarray_label(da0)
            if len(dims0) == 2:
                dim_y, dim_x = dims0[0], dims0[1]
                if autoformat:
                    auto_xlabel = (
                        _format_xarray_label(coords0[dim_x], fallback=str(dim_x))
                        if dim_x in coords0
                        else str(dim_x)
                    )
                    auto_ylabel = (
                        _format_xarray_label(coords0[dim_y], fallback=str(dim_y))
                        if dim_y in coords0
                        else str(dim_y)
                    )
                if dim_x in coords0 and dim_y in coords0:
                    cx = np.asarray(getattr(coords0[dim_x], "values", coords0[dim_x]))
                    cy = np.asarray(getattr(coords0[dim_y], "values", coords0[dim_y]))
                    if (
                        cx.ndim == 1
                        and cy.ndim == 1
                        and cx.dtype.kind in "iuf"
                        and cy.dtype.kind in "iuf"
                    ):
                        if len(eff_args) == 1:
                            eff_args = [cx, cy, da0.values]
                        else:
                            eff_args = [cx, cy, da0.values, eff_args[1]]
        elif len(eff_args) >= 3 and autoformat:
            if _is_duck_xarray_dataarray(eff_args[0]):
                auto_xlabel = _format_xarray_label(eff_args[0])
            if _is_duck_xarray_dataarray(eff_args[1]):
                auto_ylabel = _format_xarray_label(eff_args[1])
            if _is_duck_xarray_dataarray(eff_args[2]):
                auto_cbar_label_c = _format_xarray_label(eff_args[2])
        eff_args = [a.values if _is_duck_xarray_dataarray(a) else a for a in eff_args]
        if autoformat and (auto_xlabel is not None or auto_ylabel is not None):
            self._apply_autoformat_labels(auto_xlabel, auto_ylabel)

        eff_lw = (
            linewidth
            if linewidth is not None
            else (lw if lw is not None else linewidths)
        )
        eff_cmap = cmap if cmap is not None else colormap
        if eff_cmap is None and (color is not None or colors is not None):
            eff_cmap = self._resolve_monochrome_contour_cmap(color, colors, linestyles)
        if eff_cmap is None:
            if cyclic:
                eff_cmap = "twilight"
            elif diverging:
                eff_cmap = "RdBu"
            elif qualitative:
                eff_cmap = "tab10"
        # Emit UltraPlot-compatible UserWarning when explicit sequence levels override level-gen kwargs
        _is_explicit_seq_levels = levels is not None and not isinstance(
            levels, (int, float, np.number, bool)
        )
        if _is_explicit_seq_levels:
            _ignored = []
            if symmetric:
                _ignored.append("symmetric")
            if positive:
                _ignored.append("positive")
            if negative:
                _ignored.append("negative")
            if nozero:
                _ignored.append("nozero")
            if extra_kwargs.get("locator") is not None:
                _ignored.append("locator")
            if extra_kwargs.get("locator_kw") is not None:
                _ignored.append("locator_kw")
            if _ignored:
                import warnings as _warnings

                _warnings.warn(
                    f"Ignoring {', '.join(_ignored)} because explicit 'levels' were provided.",
                    UserWarning,
                    stacklevel=2,
                )
        eff_linestyles: list[str] | None = None
        if linestyles is not None:
            if isinstance(linestyles, str):
                eff_linestyles = [linestyles]
            elif isinstance(linestyles, Sequence):
                eff_linestyles = [str(item) for item in linestyles]
            else:
                eff_linestyles = [str(linestyles)]
        mappable = self._contour_impl(
            args=tuple(eff_args),
            filled=False,
            levels=levels,
            cmap=eff_cmap,
            colormap=None,
            cmap_kw=cmap_kw,
            vmin=vmin,
            vmax=vmax,
            vcenter=vcenter,
            norm=norm,
            norm_kw=norm_kw,
            values=values,
            discrete=discrete,
            robust=robust,
            symmetric=symmetric,
            positive=positive,
            negative=negative,
            nozero=nozero,
            extend=extend,
            linewidth=eff_lw,
            alpha=alpha,
            label=label,
            zorder=zorder,
            colorbar=colorbar,
            colorbar_kw=colorbar_kw,
            legend=legend,
            legend_kw=legend_kw,
            slices=slices,
            transform=transform,
            cbar_label=auto_cbar_label_c,
            autoformat=autoformat,
            linestyles=eff_linestyles,
        )
        if labels:
            self.clabel(mappable, **(dict(labels_kw) if labels_kw is not None else {}))
        return mappable

    def contourf(
        self,
        *args: Any,
        z: Any = None,
        data: Any = None,
        levels: Any = None,
        values: Any = None,
        discrete: bool | None = None,
        cmap: Any = None,
        colormap: Any = None,
        colors: Any = None,
        cmap_kw: dict[str, Any] | None = None,
        sequential: bool = False,
        cyclic: bool = False,
        diverging: bool | None = None,
        qualitative: bool = False,
        vmin: float | None = None,
        vmax: float | None = None,
        vcenter: float | None = None,
        norm: Any = None,
        norm_kw: dict[str, Any] | None = None,
        robust: bool | float | tuple[float, float] | None = None,
        symmetric: bool = False,
        positive: bool = False,
        negative: bool = False,
        nozero: bool = False,
        extend: str | None = None,
        globe: bool = False,
        edgecolor: str | None = None,
        ec: str | None = None,
        linewidth: float | None = None,
        lw: float | None = None,
        labels: bool = False,
        labels_kw: dict[str, Any] | None = None,
        inbounds: bool | None = None,
        autoformat: bool = True,
        slices: Sequence[str | int] | None = None,
        transform: Any = None,
        alpha: float = 1.0,
        label: str | None = None,
        zorder: int | None = None,
        colorbar: Any = None,
        colorbar_kw: dict[str, Any] | None = None,
        legend: Any = None,
        legend_kw: dict[str, Any] | None = None,
        **extra_kwargs: Any,
    ) -> Mappable:
        r"""Draw filled contour bands for a 2D scalar field ``Z(X, Y)``.

        Computes filled marching-squares polygon bands between consecutive
        ``levels``, returning a discrete :class:`~plotato.axes.Mappable` that
        pairs seamlessly with colorbars and optional inline contour labels.

        Parameters
        ----------
        *args : Any
            Positional ``(Z,)`` or ``(X, Y, Z)`` grid coordinates and 2D scalar
            values (1D or 2D ``X``/``Y`` matching ``Z.shape``).
        z : 2D array-like, str, or None, optional
            2D scalar field array or variable name when ``data`` is passed.
        data : Dataset, DataFrame, or mapping of str to array-like, optional
            Container resolving string keys for ``z`` and coordinates.
        levels : int, sequence of float, or None, optional
            Number of contour intervals or explicit monotonically increasing
            threshold sequence.
        values : sequence of float or None, optional
            UltraPlot alias for explicit contour threshold levels.
        discrete : bool or None, optional
            Whether to enforce discrete color bands on the mappable/colorbar.
        cmap : str, Colormap, or None, optional
            Colormap name or :class:`~plotato.colors.Colormap` instance.
        colormap : str, Colormap, or None, optional
            Long alias for ``cmap`` specifying the colormap.
        colors : sequence of str or None, optional
            Explicit per-band fill colors overriding ``cmap``.
        cmap_kw : dict of str to Any or None, optional
            Keyword arguments forwarded to :class:`~plotato.colors.Colormap`.
        sequential : bool, default False
            Force sequential colormap auto-selection.
        cyclic : bool, default False
            Force cyclic colormap auto-selection.
        diverging : bool or None, optional
            Force or disable diverging colormap auto-selection.
        qualitative : bool, default False
            Force qualitative colormap auto-selection.
        vmin : float or None, optional
            Lower normalization bound for contour levels.
        vmax : float or None, optional
            Upper normalization bound for contour levels.
        vcenter : float or None, optional
            Diverging center value for two-slope color normalization.
        norm : Normalize, str, or None, optional
            Color normalizer instance or name (e.g. ``'log'``, ``LogNorm``).
        norm_kw : dict of str to Any or None, optional
            Keyword arguments forwarded when building a named ``norm``.
        robust : bool, float, or tuple of (float, float) or None, optional
            Compute auto-level bounds from robust percentiles.
        symmetric : bool, default False
            Center auto-computed contour levels symmetrically around zero.
        positive : bool, default False
            Constrain auto-computed levels to positive values.
        negative : bool, default False
            Constrain auto-computed levels to negative values.
        nozero : bool, default False
            Omit zero from auto-generated contour levels.
        extend : {'neither', 'min', 'max', 'both'} or None, optional
            Shade out-of-range regions below the lowest and/or above the
            highest contour level and add matching colorbar arrow caps.
        globe : bool, default False
            Ensure cyclic longitudinal wrap-around on global geographic grids.
        edgecolor : str or None, optional
            Optional stroke color outlining contour band boundaries.
        ec : str or None, optional
            Short alias for ``edgecolor``.
        linewidth : float or None, optional
            Stroke width in points for optional contour band outlines.
        lw : float or None, optional
            Short alias for ``linewidth`` in points.
        labels : bool, default False
            If ``True``, overlay inline contour level labels via :meth:`clabel`.
        labels_kw : dict of str to Any or None, optional
            Extra keyword arguments forwarded to :meth:`clabel`.
        inbounds : bool or None, optional
            Restrict level auto-ranging to points within explicit axes bounds.
        autoformat : bool, default True
            Automatically apply xarray/DataFrame axis labels and units.
        slices : sequence of (str or int) or None, optional
            Optional slice selectors reducing ND arrays to 2D.
        transform : Transform or str or None, optional
            Source coordinate transform or geographic CRS.
        alpha : float, default 1.0
            Fill opacity of contour bands in ``[0, 1]``.
        label : str or None, optional
            Optional legend label for the filled contour layer.
        zorder : int or None, optional
            Drawing order relative to other artists.
        colorbar : bool, str, or None, optional
            If truthy (or location string like ``'r'``), attach a colorbar.
        colorbar_kw : dict of str to Any or None, optional
            Keyword arguments forwarded to ``self.colorbar()``.
        legend : bool, str, or None, optional
            If truthy (or location string like ``'ur'``), attach an axes legend.
        legend_kw : dict of str to Any or None, optional
            Keyword arguments forwarded to ``self.legend()``.
        **extra_kwargs : Any
            Additional filled-contour keyword arguments.

        Returns
        -------
        Mappable
            Discrete contour handle usable with ``colorbar(...)`` and
            ``clabel(...)``.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> x = np.linspace(-3.0, 3.0, 60)
        >>> y = np.linspace(-3.0, 3.0, 60)
        >>> X, Y = np.meshgrid(x, y)
        >>> Z = np.sin(0.9 * X) * np.cos(0.9 * Y) + 0.3 * np.exp(-0.4 * (X ** 2 + Y ** 2))
        >>> fig, ax = plt.subplots(refwidth=4.2, refheight=3.4)
        >>> m = ax.contourf(X, Y, Z, levels=11, cmap="viridis", extend="both", colorbar="r",
        ...                 colorbar_kw={"label": "Potential ($\\Phi$, V)"})
        >>> ax.format(xlabel="Position ($x$, m)", ylabel="Position ($y$, m)")
        >>> fig.save("contourf_potential.svg")
        """
        raw_args = list(args)
        if not raw_args and z is not None:
            raw_args = [z]
        if data is not None:
            raw_args = [data[a] if isinstance(a, str) else a for a in raw_args]
        auto_xlabel_f: str | None = None
        auto_ylabel_f: str | None = None
        auto_cbar_label_cf: str | None = None
        if len(raw_args) in (1, 2) and _is_duck_xarray_dataarray(raw_args[0]):
            da0 = raw_args[0]
            dims0 = tuple(getattr(da0, "dims", ()))
            coords0 = getattr(da0, "coords", {})
            if autoformat:
                auto_cbar_label_cf = _format_xarray_label(da0)
            if len(dims0) == 2:
                dim_y, dim_x = dims0[0], dims0[1]
                if autoformat:
                    auto_xlabel_f = (
                        _format_xarray_label(coords0[dim_x], fallback=str(dim_x))
                        if dim_x in coords0
                        else str(dim_x)
                    )
                    auto_ylabel_f = (
                        _format_xarray_label(coords0[dim_y], fallback=str(dim_y))
                        if dim_y in coords0
                        else str(dim_y)
                    )
                if dim_x in coords0 and dim_y in coords0:
                    cx = np.asarray(getattr(coords0[dim_x], "values", coords0[dim_x]))
                    cy = np.asarray(getattr(coords0[dim_y], "values", coords0[dim_y]))
                    if (
                        cx.ndim == 1
                        and cy.ndim == 1
                        and cx.dtype.kind in "iuf"
                        and cy.dtype.kind in "iuf"
                    ):
                        if len(raw_args) == 1:
                            raw_args = [cx, cy, da0.values]
                        else:
                            raw_args = [cx, cy, da0.values, raw_args[1]]
        elif len(raw_args) >= 3 and autoformat:
            if _is_duck_xarray_dataarray(raw_args[0]):
                auto_xlabel_f = _format_xarray_label(raw_args[0])
            if _is_duck_xarray_dataarray(raw_args[1]):
                auto_ylabel_f = _format_xarray_label(raw_args[1])
            if _is_duck_xarray_dataarray(raw_args[2]):
                auto_cbar_label_cf = _format_xarray_label(raw_args[2])
        raw_args = [a.values if _is_duck_xarray_dataarray(a) else a for a in raw_args]
        if autoformat and (auto_xlabel_f is not None or auto_ylabel_f is not None):
            self._apply_autoformat_labels(auto_xlabel_f, auto_ylabel_f)
        eff_args: tuple[Any, ...] = tuple(raw_args)
        if globe and len(eff_args) == 3:
            gx, gy, gz = _wrap_globe_grid(
                np.asarray(eff_args[0], dtype=np.float64),
                np.asarray(eff_args[1], dtype=np.float64),
                np.asarray(eff_args[2], dtype=np.float64),
            )
            eff_args = (gx, gy, gz)
        eff_cmap = cmap if cmap is not None else colormap
        if eff_cmap is None and colors is not None:
            eff_cmap = Colormap(
                [colors, colors] if isinstance(colors, str) else list(colors)
            )
        if eff_cmap is None:
            if cyclic:
                eff_cmap = "twilight"
            elif diverging:
                eff_cmap = "RdBu"
            elif qualitative:
                eff_cmap = "tab10"
        # Emit UltraPlot-compatible UserWarning when explicit sequence levels override level-gen kwargs
        _is_explicit_seq_levels = levels is not None and not isinstance(
            levels, (int, float, np.number, bool)
        )
        if _is_explicit_seq_levels:
            _ignored = []
            if symmetric:
                _ignored.append("symmetric")
            if positive:
                _ignored.append("positive")
            if negative:
                _ignored.append("negative")
            if nozero:
                _ignored.append("nozero")
            if extra_kwargs.get("locator") is not None:
                _ignored.append("locator")
            if extra_kwargs.get("locator_kw") is not None:
                _ignored.append("locator_kw")
            if _ignored:
                import warnings as _warnings

                _warnings.warn(
                    f"Ignoring {', '.join(_ignored)} because explicit 'levels' were provided.",
                    UserWarning,
                    stacklevel=2,
                )
        mappable = self._contour_impl(
            args=eff_args,
            filled=True,
            levels=levels,
            cmap=eff_cmap,
            colormap=None,
            cmap_kw=cmap_kw,
            vmin=vmin,
            vmax=vmax,
            vcenter=vcenter,
            norm=norm,
            norm_kw=norm_kw,
            values=values,
            discrete=discrete,
            robust=robust,
            symmetric=symmetric,
            positive=positive,
            negative=negative,
            nozero=nozero,
            extend=extend,
            linewidth=1.0,
            alpha=alpha,
            label=label,
            zorder=zorder,
            colorbar=colorbar,
            colorbar_kw=colorbar_kw,
            legend=legend,
            legend_kw=legend_kw,
            slices=slices,
            transform=transform,
            cbar_label=auto_cbar_label_cf,
            autoformat=autoformat,
        )
        eff_ec = edgecolor if edgecolor is not None else ec
        eff_lw = linewidth if linewidth is not None else lw
        if eff_ec is not None and str(eff_ec).strip().lower() != "none":
            saved_contour_data = self._last_contour_data
            edge_zorder = (int(zorder) + 1) if zorder is not None else None
            self.contour(
                *eff_args,
                levels=mappable.levels,
                color=eff_ec,
                linewidth=float(eff_lw) if eff_lw is not None else 0.8,
                linestyles="solid",
                slices=slices,
                transform=transform,
                alpha=alpha,
                zorder=edge_zorder,
            )
            self._last_mappable = mappable
            if saved_contour_data is not None:
                self._last_contour_data = saved_contour_data
        if labels:
            self.clabel(mappable, **(dict(labels_kw) if labels_kw is not None else {}))
        return mappable

    def quiver(
        self,
        *args: Any,
        color: str | None = None,
        c: Any = None,
        cmap: Any = None,
        colormap: Any = None,
        cmap_kw: dict[str, Any] | None = None,
        norm: Any = None,
        norm_kw: dict[str, Any] | None = None,
        levels: Any = None,
        values: Any = None,
        discrete: bool | None = None,
        vmin: float | None = None,
        vmax: float | None = None,
        vcenter: float | None = None,
        robust: bool | float | tuple[float, float] | None = None,
        symmetric: bool = False,
        positive: bool = False,
        negative: bool = False,
        nozero: bool = False,
        extend: str | None = None,
        scale: float | None = None,
        units: str | None = None,
        scale_units: str | None = None,
        angles: str | None = None,
        pivot: str | None = None,
        width: float | None = None,
        linewidth: float | None = None,
        lw: float | None = None,
        head_length: float = 4.0,
        headlength: float | None = None,
        head_width: float = 3.0,
        headwidth: float | None = None,
        alpha: float = 1.0,
        label: str | None = None,
        zorder: int | None = None,
        colorbar: Any = None,
        colorbar_kw: dict[str, Any] | None = None,
        legend: Any = None,
        legend_kw: dict[str, Any] | None = None,
    ) -> Mappable | Axes:
        r"""Plot a 2D vector field of straight arrows with optional scalar color mapping.

        Draws tangent arrows at regular or scattered ``(X, Y)`` positions with
        components ``(U, V)``, optionally colored by vector magnitude or an
        explicit scalar field ``C`` through ``cmap`` and ``norm``.

        Parameters
        ----------
        *args : Any
            Positional ``(U, V)``, ``(U, V, C)``, ``(X, Y, U, V)``, or
            ``(X, Y, U, V, C)`` coordinate, vector, and optional scalar arrays.
        color : str or None, optional
            Uniform arrow stroke and head color (ignored when color-mapping).
        c : array-like of float or str or None, optional
            Scalar array matching ``U`` mapped through ``cmap``, or uniform
            color string.
        cmap : str, Colormap, or None, optional
            Colormap used to color arrows by ``c`` (or speed when ``c`` is
            omitted and ``cmap`` is set).
        colormap : str, Colormap, or None, optional
            Long alias for ``cmap`` specifying the colormap.
        cmap_kw : dict of str to Any or None, optional
            Keyword arguments forwarded to :class:`~plotato.colors.Colormap`.
        norm : Normalize, str, or None, optional
            Color normalizer instance or name applied to arrow scalars.
        norm_kw : dict of str to Any or None, optional
            Keyword arguments forwarded when building a named ``norm``.
        levels : int, sequence of float, or None, optional
            Discrete color level count or explicit monotonic level edges.
        values : sequence of float or None, optional
            UltraPlot alias for discrete color level centers.
        discrete : bool or None, optional
            Whether to quantize arrow colors into discrete bands.
        vmin : float or None, optional
            Lower normalization bound for scalar arrow colors.
        vmax : float or None, optional
            Upper normalization bound for scalar arrow colors.
        vcenter : float or None, optional
            Diverging center value for two-slope color normalization.
        robust : bool, float, or tuple of (float, float) or None, optional
            Compute color limits from robust percentiles.
        symmetric : bool, default False
            Center color limits symmetrically around zero or ``vcenter``.
        positive : bool, default False
            Constrain color limits to non-negative values.
        negative : bool, default False
            Constrain color limits to non-positive values.
        nozero : bool, default False
            Exclude zero from auto-generated discrete color levels.
        extend : {'neither', 'min', 'max', 'both'} or None, optional
            Out-of-range colorbar extension arrows.
        scale : float or None, optional
            Arrow length scaling divisor (larger values draw shorter arrows;
            auto-scaled when ``None``).
        units : str or None, optional
            Arrow dimension coordinate units (e.g. ``'width'``, ``'xy'``).
        scale_units : str or None, optional
            Units interpreting ``scale`` (e.g. ``'xy'``, ``'inches'``).
        angles : {'uv', 'xy'} or None, optional
            Convention determining arrow orientation (``'uv'`` in display space
            or ``'xy'`` in data coordinates).
        pivot : {'tail', 'mid', 'middle', 'tip'} or None, optional
            Anchor point of each arrow relative to ``(X, Y)``.
        width : float or None, optional
            Shaft width scaling parameter.
        linewidth : float or None, optional
            Arrow shaft stroke width in points.
        lw : float or None, optional
            Short alias for ``linewidth`` in points.
        head_length : float, default 4.0
            Arrowhead length in points (overridden by ``headlength`` when set).
        headlength : float or None, optional
            Matplotlib-style alias overriding ``head_length``.
        head_width : float, default 3.0
            Arrowhead base width in points (overridden by ``headwidth`` when
            set).
        headwidth : float or None, optional
            Matplotlib-style alias overriding ``head_width``.
        alpha : float, default 1.0
            Opacity of arrow shafts and heads in ``[0, 1]``.
        label : str or None, optional
            Legend label for the quiver field.
        zorder : int or None, optional
            Drawing order relative to other artists.
        colorbar : bool, str, or None, optional
            If truthy (or location string like ``'r'``), attach a colorbar when
            arrows are color-mapped.
        colorbar_kw : dict of str to Any or None, optional
            Keyword arguments forwarded to ``self.colorbar()``.
        legend : bool, str, or None, optional
            If truthy (or location string like ``'ur'``), attach an axes legend.
        legend_kw : dict of str to Any or None, optional
            Keyword arguments forwarded to ``self.legend()``.

        Returns
        -------
        Mappable or Axes
            :class:`~plotato.axes.Mappable` when color-mapped, otherwise this
            :class:`~plotato.axes.Axes`.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> x = np.linspace(-2.0, 2.0, 12)
        >>> y = np.linspace(-2.0, 2.0, 12)
        >>> X, Y = np.meshgrid(x, y)
        >>> U = -Y
        >>> V = X
        >>> speed = np.hypot(U, V)
        >>> fig, ax = plt.subplots(refwidth=4.0, refheight=3.4)
        >>> m = ax.quiver(X, Y, U, V, speed, cmap="plasma", colorbar="r",
        ...               colorbar_kw={"label": "Speed ($|\\mathbf{u}|$, m/s)"})
        >>> ax.format(xlabel="Position ($x$, m)", ylabel="Position ($y$, m)", aspect="equal")
        >>> fig.save("quiver_rotation_field.svg")
        """
        _ = (units, scale_units, angles, pivot)
        c_arr: Any = None
        if len(args) in (2, 3):
            u = np.asarray(args[0], dtype=np.float64)
            v = np.asarray(args[1], dtype=np.float64)
            if len(args) == 3:
                c_arr = args[2]
            if u.ndim == 2:
                nrows, ncols = u.shape
                x, y = np.meshgrid(
                    np.arange(ncols, dtype=np.float64),
                    np.arange(nrows, dtype=np.float64),
                )
            else:
                x = np.arange(u.size, dtype=np.float64)
                y = np.zeros_like(x)
        elif len(args) in (4, 5):
            x = np.asarray(args[0], dtype=np.float64)
            y = np.asarray(args[1], dtype=np.float64)
            u = np.asarray(args[2], dtype=np.float64)
            v = np.asarray(args[3], dtype=np.float64)
            if len(args) == 5:
                c_arr = args[4]
            if x.ndim == 1 and y.ndim == 1 and u.ndim == 2:
                if u.shape == (y.size, x.size):
                    x, y = np.meshgrid(x, y)
        else:
            raise TypeError(
                "quiver() expects (U, V), (U, V, C), (X, Y, U, V), or (X, Y, U, V, C)"
            )

        if c_arr is None and c is not None and not isinstance(c, str):
            c_arr = c

        eff_lw = linewidth if linewidth is not None else lw
        if eff_lw is None and width is not None:
            w_val = float(width)
            eff_lw = max(0.6, w_val * 300.0) if w_val <= 0.1 else w_val
        eff_hl = float(headlength) if headlength is not None else float(head_length)
        eff_hw = float(headwidth) if headwidth is not None else float(head_width)

        if c_arr is not None:
            raw_cmap = cmap if cmap is not None else colormap
            c_np = np.asarray(c_arr, dtype=np.float64).ravel()
            mappable = self._resolve_2d_style(
                c_np,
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

            if isinstance(raw_cmap, Colormap):
                cm_obj = Colormap(raw_cmap, **(cmap_kw or {})) if cmap_kw else raw_cmap
            elif isinstance(raw_cmap, (list, tuple)):
                cm_obj = Colormap(raw_cmap, **(cmap_kw or {}))
            elif isinstance(raw_cmap, str):
                custom = _lookup_custom_cmap(raw_cmap.strip())
                if custom is not None:
                    cm_obj = Colormap(custom, **(cmap_kw or {})) if cmap_kw else custom
                else:
                    cm_obj = Colormap(mappable.colormap, **(cmap_kw or {}))
            else:
                cm_obj = Colormap(mappable.colormap)

            x_flat = np.asarray(x, dtype=np.float64).ravel()
            y_flat = np.asarray(y, dtype=np.float64).ravel()
            u_flat = np.asarray(u, dtype=np.float64).ravel()
            v_flat = np.asarray(v, dtype=np.float64).ravel()
            if c_np.size != x_flat.size:
                raise ValueError(
                    f"quiver() C length ({c_np.size}) != arrow count ({x_flat.size})"
                )

            if mappable.norm is not None and callable(mappable.norm):
                t_vals = np.asarray(mappable.norm(c_np), dtype=np.float64)
            else:
                span = mappable.vmax - mappable.vmin
                t_vals = (
                    (c_np - mappable.vmin) / span
                    if span > 0.0
                    else np.full(c_np.shape, 0.5, dtype=np.float64)
                )
            t_vals = np.clip(np.where(np.isfinite(t_vals), t_vals, 0.5), 0.0, 1.0)

            n_bins = (
                max(2, len(mappable.levels) - 1)
                if mappable.levels is not None and len(mappable.levels) >= 2
                else 32
            )
            bin_ids = np.clip(
                np.floor(t_vals * (n_bins - 1e-9)).astype(int), 0, n_bins - 1
            )

            eff_scale = scale
            if eff_scale is None and x_flat.size > 0:
                mags = np.hypot(u_flat, v_flat)
                finite_mags = mags[np.isfinite(mags)]
                max_mag = float(np.max(finite_mags)) if finite_mags.size > 0 else 0.0
                if max_mag > 0.0:
                    x_fin = x_flat[np.isfinite(x_flat)]
                    y_fin = y_flat[np.isfinite(y_flat)]
                    x_span = (
                        float(np.max(x_fin) - np.min(x_fin)) if x_fin.size > 1 else 1.0
                    )
                    y_span = (
                        float(np.max(y_fin) - np.min(y_fin)) if y_fin.size > 1 else 1.0
                    )
                    ref_span = max(x_span, y_span, 1.0)
                    grid_step = ref_span / max(1.0, math.sqrt(float(x_flat.size)) - 1.0)
                    eff_scale = (0.8 * grid_step) / max_mag

            first_bin = True
            for b in range(n_bins):
                mask = bin_ids == b
                if not np.any(mask):
                    continue
                t_rep = (b + 0.5) / n_bins if n_bins > 1 else 0.5
                if n_bins > 1 and mappable.levels is None:
                    t_rep = b / float(n_bins - 1)
                hex_col = cm_obj.sample(t_rep)
                self._handle.add_quiver(
                    self._id,
                    x_flat[mask],
                    y_flat[mask],
                    u_flat[mask],
                    v_flat[mask],
                    color=hex_col,
                    scale=eff_scale,
                    linewidth=eff_lw,
                    head_length=eff_hl,
                    head_width=eff_hw,
                    alpha=float(alpha),
                    label=label if first_bin else None,
                    zorder=zorder,
                )
                first_bin = False

            self._maybe_add_guides(
                mappable,
                colorbar=colorbar,
                colorbar_kw=colorbar_kw,
                legend=legend,
                legend_kw=legend_kw,
            )
            return mappable

        self._handle.add_quiver(
            self._id,
            x,
            y,
            u,
            v,
            color=color if color is not None else (c if isinstance(c, str) else None),
            scale=scale,
            linewidth=eff_lw,
            head_length=eff_hl,
            head_width=eff_hw,
            alpha=float(alpha),
            label=label,
            zorder=zorder,
        )
        self._maybe_add_guides(
            None,
            colorbar=colorbar,
            colorbar_kw=colorbar_kw,
            legend=legend,
            legend_kw=legend_kw,
        )
        return self

    @staticmethod
    def _resolve_datashade_mappable_style(
        eff_norm: Any,
        eff_how: str,
        base_cmap: str,
        rust_cmap: str,
        cbar_log_scale: bool,
    ) -> tuple[str, Any]:
        """Choose `(colormap, norm)` for a scalar datashade Mappable without double-warping."""
        how_l = str(eff_how).strip().lower()
        if eff_norm is not None and how_l != "eq_hist":
            if rust_cmap.startswith("__datashade_") and not cbar_log_scale:
                # Rust produced a warped LUT (e.g. uniform span or non-positive log fallback)
                return (rust_cmap, None)
            if cbar_log_scale and not rust_cmap.startswith("__datashade_"):
                return (base_cmap, eff_norm)
            if how_l == "linear" or how_l.startswith("power"):
                return (base_cmap, eff_norm)
            return (rust_cmap, None)
        if cbar_log_scale:
            return (rust_cmap, _resolve_norm("log"))
        return (rust_cmap, None)

    def _refresh_datashade_layers(self) -> None:
        """Re-aggregate registered datashade layers in place and sync bound colorbars."""
        if not self._datashade_layers:
            return
        protected = (
            self._figure._collect_live_datashade_colormaps()
            if self._figure is not None
            else None
        )
        for layer in self._datashade_layers:
            if layer["mode"] == "categorical":
                _cmin, _cmax, total_binned, res_cmap, _, _ = (
                    self._handle.add_datashade_categorical(
                        self._id,
                        layer["x"],
                        layer["y"],
                        layer["codes"],
                        layer["rgba_colors"],
                        nx=layer["nx"],
                        ny=layer["ny"],
                        x_range=layer["x_range"],
                        y_range=layer["y_range"],
                        how=layer["how"],
                        spread_px=layer["spread"],
                        dynspread=layer["dynspread"],
                        alpha=layer["alpha"],
                        min_alpha=layer["min_alpha"],
                        zorder=layer["zorder"],
                        label=layer["label"],
                        replace_idx=layer["series_index"],
                        protected_colormaps=protected,
                    )
                )
                m = layer["mappable"]
                m.colormap = res_cmap
                m.total_binned = int(total_binned)
                m._sync_bound_colorbars()
            else:
                fn = (
                    self._handle.add_datashade_lines
                    if layer["mode"] == "lines"
                    else self._handle.add_datashade_points
                )
                res_vmin, res_vmax, total_binned, res_cmap, _, cbar_log_scale = fn(
                    self._id,
                    layer["x"],
                    layer["y"],
                    values=layer["values"],
                    nx=layer["nx"],
                    ny=layer["ny"],
                    x_range=layer["x_range"],
                    y_range=layer["y_range"],
                    vmin=layer["vmin"],
                    vmax=layer["vmax"],
                    agg=layer["agg"],
                    how=layer["how"],
                    cmap=layer["cmap"],
                    spread_px=layer["spread"],
                    dynspread=layer["dynspread"],
                    alpha=layer["alpha"],
                    min_alpha=layer["min_alpha"],
                    zorder=layer["zorder"],
                    label=layer["label"],
                    replace_idx=layer["series_index"],
                    protected_colormaps=protected,
                )
                m = layer["mappable"]
                m_cmap, m_norm = self._resolve_datashade_mappable_style(
                    layer["eff_norm"],
                    layer["how"],
                    layer["cmap"],
                    res_cmap,
                    bool(cbar_log_scale),
                )
                m.vmin = float(res_vmin)
                m.vmax = float(res_vmax)
                m.colormap = m_cmap
                m.norm = m_norm
                m.total_binned = int(total_binned)
                m._sync_bound_colorbars()
        keep = (
            self._figure._collect_live_datashade_colormaps()
            if self._figure is not None
            else None
        )
        self._handle.prune_datashade_colormaps(keep_colormaps=keep)

    def datashade(
        self,
        x: Any,
        y: Any,
        *,
        values: Any = None,
        categories: Any = None,
        color_key: Any = None,
        kind: str = "points",
        agg: str = "count",
        how: str | None = None,
        cmap: Any = "viridis",
        nx: int | None = None,
        ny: int | None = None,
        bins: int | tuple[int, int] | None = None,
        resolution: int | tuple[int, int] | None = None,
        xlim: tuple[float, float] | None = None,
        ylim: tuple[float, float] | None = None,
        vmin: float | None = None,
        vmax: float | None = None,
        norm: Any = None,
        spread: int = 0,
        dynspread: bool = False,
        alpha: float = 1.0,
        min_alpha: float = 0.15,
        colorbar: Any = None,
        colorbar_kw: dict[str, Any] | None = None,
        legend: Any = None,
        legend_kw: dict[str, Any] | None = None,
        zorder: int | None = None,
        label: str | None = None,
    ) -> Mappable:
        r"""Aggregate and shade millions of 2D points, polylines, or categories in pure Rust.

        Bins ``(x, y)`` onto an ``nx x ny`` raster grid in a single zero-copy
        Rust pass, applies a perceptual transfer function (``eq_hist``, ``log``,
        ``cbrt``, ``linear``, or ``power``), optionally dilates sparse pixels
        (``spread`` / ``dynspread``), and attaches a transparent-background RGBA
        raster layer compatible with SVG, PDF, CPU PNG, WGPU, Typst, and HTML
        backends.

        Parameters
        ----------
        x : 1D array-like
            X-coordinates of points or polyline vertices (``NaN``/``Inf`` breaks
            polylines and is skipped for points); contiguous ``float64`` arrays
            are borrowed zero-copy by Rust.
        y : 1D array-like
            Y-coordinates matching the length of ``x`` (contiguous ``float64``
            arrays are borrowed zero-copy by Rust).
        values : 1D array-like or None, optional
            Per-point scalar values required when ``agg`` is ``'sum'``,
            ``'mean'``, ``'min'``, ``'max'``, or ``'std'``.
        categories : 1D array-like or None, optional
            Per-point integer or label categories for categorical color
            compositing.
        color_key : dict or sequence of colors or None, optional
            Mapping ``{category_label: color}`` or palette sequence used with
            ``categories``.
        kind : {'points', 'lines'}, default 'points'
            Rasterize discrete points (``'points'``) or connected polylines
            (``'lines'``).
        agg : {'count', 'sum', 'mean', 'min', 'max', 'std', 'any'}, default 'count'
            Per-pixel aggregation operator.
        how : {'eq_hist', 'log', 'cbrt', 'linear', 'sqrt', 'power(<gamma>)'} or None, optional
            Transfer function applied prior to colormapping (defaults to
            ``'eq_hist'``, or inferred from ``norm`` when ``norm`` is supplied).
        cmap : str or Colormap, default 'viridis'
            Colormap applied to aggregated pixel intensities.
        nx : int or None, optional
            Raster width in pixels (defaults to ``600``).
        ny : int or None, optional
            Raster height in pixels (defaults to ``400``).
        bins : int or tuple of (int, int) or None, optional
            Convenience alias setting ``(nx, ny)`` bin dimensions.
        resolution : int or tuple of (int, int) or None, optional
            Convenience alias setting ``(nx, ny)`` raster resolution.
        xlim : tuple of (float, float) or None, optional
            Explicit horizontal binning bounds ``(xmin, xmax)``; inferred from
            axes limits or finite data when omitted.
        ylim : tuple of (float, float) or None, optional
            Explicit vertical binning bounds ``(ymin, ymax)``; inferred from
            axes limits or finite data when omitted.
        vmin : float or None, optional
            Explicit lower bound for color scaling.
        vmax : float or None, optional
            Explicit upper bound for color scaling.
        norm : Normalize, str, or None, optional
            Color normalizer instance or name (e.g. ``'log'``, ``'linear'``,
            ``LogNorm``, ``PowerNorm``).
        spread : int, default 0
            Fixed circular pixel dilation radius for sparse point clouds.
        dynspread : bool, default False
            Automatically choose a small dilation radius when pixels are sparse.
        alpha : float, default 1.0
            Global raster opacity in ``[0, 1]`` (empty pixels stay transparent).
        min_alpha : float, default 0.15
            Minimum opacity for non-empty pixels in ``[0, 1]``.
        colorbar : bool, str, or None, optional
            If truthy (or location string like ``'r'``, ``'b'``), attach a
            colorbar.
        colorbar_kw : dict of str to Any or None, optional
            Extra keyword arguments forwarded to :meth:`colorbar`.
        legend : bool, str, or None, optional
            Attach an axes legend when ``label`` or ``categories`` is provided.
        legend_kw : dict of str to Any or None, optional
            Extra keyword arguments forwarded to :meth:`legend`.
        zorder : int or None, optional
            Drawing layer order (default ``1``).
        label : str or None, optional
            Optional series label.

        Returns
        -------
        Mappable
            Color-mapped handle carrying ``vmin``, ``vmax``, ``colormap``, and
            ``total_binned``, directly usable with ``fig.colorbar(m)`` or
            ``ax.colorbar(m)``.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> rng = np.random.default_rng(42)
        >>> x = rng.standard_normal(50_000)
        >>> y = 0.65 * x + 0.75 * rng.standard_normal(50_000)
        >>> fig, ax = plt.subplots(refwidth=4.0, refheight=3.4)
        >>> m = ax.datashade(x, y, cmap="fire", colorbar="r", colorbar_kw={"label": "Density ($N$)"})
        >>> ax.format(xlabel="Feature ($x_1$)", ylabel="Feature ($x_2$)")
        >>> fig.save("datashade_cloud.svg")
        """

        def _prep_1d(arr: Any) -> Any:
            if isinstance(arr, np.ndarray):
                if arr.ndim == 1:
                    return arr
                return arr.ravel()
            return np.asarray(arr, dtype=np.float64).ravel()

        def _resolve_res(
            nx_v: int | None,
            ny_v: int | None,
            bins_v: Any,
            res_v: Any,
        ) -> tuple[int, int]:
            if bins_v is not None and res_v is not None:
                raise ValueError("specify at most one of 'bins' or 'resolution'")
            alias = bins_v if bins_v is not None else res_v
            ax_nx, ax_ny = nx_v, ny_v
            if alias is not None:
                if isinstance(alias, (int, np.integer)) and not isinstance(alias, bool):
                    alias_nx = alias_ny = int(alias)
                elif isinstance(alias, (tuple, list, np.ndarray)) and len(alias) == 2:
                    alias_nx, alias_ny = int(alias[0]), int(alias[1])
                else:
                    raise ValueError(
                        f"bins/resolution must be an int or 2-tuple (nx, ny), got {alias!r}"
                    )
                if ax_nx is None:
                    ax_nx = alias_nx
                if ax_ny is None:
                    ax_ny = alias_ny
            return (
                600 if ax_nx is None else int(ax_nx),
                400 if ax_ny is None else int(ax_ny),
            )

        kind_norm = str(kind).strip().lower()
        if kind_norm not in ("points", "point", "scatter", "lines", "line", "polyline"):
            raise ValueError(
                f"datashade() kind must be 'points' or 'lines', got {kind!r}"
            )
        agg_norm = str(agg).strip().lower()
        if agg_norm not in (
            "count",
            "sum",
            "mean",
            "avg",
            "min",
            "max",
            "std",
            "stddev",
            "any",
        ):
            raise ValueError(
                f"unknown datashade agg {agg!r}; expected one of: count, sum, mean, min, max, std, any"
            )

        x_in = _prep_1d(x)
        y_in = _prep_1d(y)
        v_in = None if values is None else _prep_1d(values)

        eff_nx, eff_ny = _resolve_res(nx, ny, bins, resolution)
        eff_xrange = (float(xlim[0]), float(xlim[1])) if xlim is not None else None
        eff_yrange = (float(ylim[0]), float(ylim[1])) if ylim is not None else None
        eff_zorder = (
            round(float(zorder))
            if zorder is not None and not isinstance(zorder, bool)
            else None
        )
        eff_spread = int(spread)
        if eff_spread < 0:
            raise ValueError(f"spread must be >= 0, got {spread}")

        eff_norm: Any = None
        eff_vmin: float | None = float(vmin) if vmin is not None else None
        eff_vmax: float | None = float(vmax) if vmax is not None else None
        eff_how = how
        if norm is not None:
            eff_norm = _resolve_norm(norm) if isinstance(norm, str) else norm
            if eff_vmin is None and getattr(eff_norm, "vmin", None) is not None:
                eff_vmin = float(eff_norm.vmin)
            if eff_vmax is None and getattr(eff_norm, "vmax", None) is not None:
                eff_vmax = float(eff_norm.vmax)
            if eff_how is None:
                norm_cls = type(eff_norm).__name__.lower()
                norm_kind = str(getattr(eff_norm, "kind", "")).lower()
                if "log" in norm_cls or norm_kind == "log":
                    eff_how = "log"
                elif "power" in norm_cls or norm_kind == "power":
                    gamma_val = float(getattr(eff_norm, "gamma", 0.5))
                    eff_how = f"power({gamma_val})"
                else:
                    eff_how = "linear"
        if eff_how is None:
            eff_how = "eq_hist"

        if categories is not None:
            if kind_norm in ("lines", "line", "polyline"):
                raise ValueError("categorical datashade only supports kind='points'")
            if v_in is not None:
                raise ValueError(
                    "datashade() cannot combine 'categories' with 'values'"
                )
            cat_arr = np.asarray(categories).ravel()
            if cat_arr.shape[0] != x_in.shape[0]:
                raise ValueError(
                    f"datashade categories length ({cat_arr.shape[0]}) != x length ({x_in.shape[0]})"
                )

            def _validate_u32_ints(arr: np.ndarray) -> np.ndarray:
                if arr.size == 0:
                    return np.empty(0, dtype=np.uint32)
                if arr.dtype == np.dtype("O"):
                    out_u32 = np.empty(arr.shape[0], dtype=np.uint32)
                    for i_c, val in enumerate(arr.tolist()):
                        if isinstance(val, bool) or not isinstance(
                            val, (int, np.integer)
                        ):
                            raise TypeError(
                                f"category value {val!r} is not a non-negative integer"
                            )
                        iv = int(val)
                        if iv < 0 or iv > 0xFFFFFFFF:
                            raise ValueError(
                                f"integer category {iv} out of uint32 range [0, 4294967295]"
                            )
                        out_u32[i_c] = iv
                    return out_u32
                if arr.dtype.kind == "i":
                    min_v = int(np.min(arr))
                    max_v = int(np.max(arr))
                    if min_v < 0:
                        raise ValueError(
                            f"integer categories must be non-negative, got {min_v}"
                        )
                    if max_v > 0xFFFFFFFF:
                        raise ValueError(
                            f"integer category {max_v} out of uint32 range [0, 4294967295]"
                        )
                    return np.ascontiguousarray(arr, dtype=np.uint32)
                if arr.dtype.kind == "u":
                    max_v = int(np.max(arr))
                    if max_v > 0xFFFFFFFF:
                        raise ValueError(
                            f"integer category {max_v} out of uint32 range [0, 4294967295]"
                        )
                    return np.ascontiguousarray(arr, dtype=np.uint32)
                raise ValueError(f"expected integer categories, got dtype {arr.dtype}")

            if isinstance(color_key, Mapping):
                key_order = list(color_key.keys())
                key_to_idx = {k: idx for idx, k in enumerate(key_order)}
                if cat_arr.dtype.kind in ("i", "u") and all(
                    isinstance(k, (int, np.integer)) and not isinstance(k, bool)
                    for k in key_order
                ):
                    codes_checked = _validate_u32_ints(cat_arr)
                    max_k = max((int(k) for k in key_order), default=-1)
                    if (
                        max_k >= 0
                        and max_k < 4096
                        and {int(k) for k in key_order} == set(range(max_k + 1))
                    ):
                        if (
                            codes_checked.size > 0
                            and int(np.max(codes_checked)) > max_k
                        ):
                            raise ValueError(
                                f"category {int(np.max(codes_checked))} missing from color_key"
                            )
                        codes = codes_checked
                        color_specs = [color_key[i] for i in range(max_k + 1)]
                    else:
                        codes = np.empty(cat_arr.shape[0], dtype=np.uint32)
                        for idx_i, val in enumerate(cat_arr.tolist()):
                            if val not in key_to_idx:
                                raise ValueError(
                                    f"category {val!r} missing from color_key"
                                )
                            codes[idx_i] = key_to_idx[val]
                        color_specs = [color_key[k] for k in key_order]
                else:
                    codes = np.empty(cat_arr.shape[0], dtype=np.uint32)
                    for idx_i, val in enumerate(cat_arr.tolist()):
                        if val not in key_to_idx:
                            raise ValueError(f"category {val!r} missing from color_key")
                        codes[idx_i] = key_to_idx[val]
                    color_specs = [color_key[k] for k in key_order]
            elif cat_arr.dtype.kind in ("i", "u") or (
                cat_arr.dtype == np.dtype("O")
                and cat_arr.size > 0
                and all(
                    isinstance(v, (int, np.integer)) and not isinstance(v, bool)
                    for v in cat_arr.tolist()
                )
            ):
                codes = _validate_u32_ints(cat_arr)
                if color_key is not None:
                    color_specs = list(color_key)
                    if codes.size > 0 and int(np.max(codes)) >= len(color_specs):
                        raise ValueError(
                            f"category index {int(np.max(codes))} out of bounds for color_key of length {len(color_specs)}"
                        )
                else:
                    if codes.size > 0 and int(np.max(codes)) >= 4096:
                        uniq_ids, inv_ids = np.unique(codes, return_inverse=True)
                        codes = np.ascontiguousarray(inv_ids, dtype=np.uint32)
                        n_cats = int(uniq_ids.size)
                    else:
                        n_cats = int(np.max(codes)) + 1 if codes.size > 0 else 0
                    cyc = Cycle(rc["cycle"])
                    color_specs = [cyc.color_at(i) for i in range(max(n_cats, 1))]
            else:
                unique_vals, inv = np.unique(cat_arr, return_inverse=True)
                codes = np.ascontiguousarray(inv, dtype=np.uint32)
                n_cats = int(unique_vals.size)
                if color_key is not None:
                    color_specs = list(color_key)
                    if n_cats > len(color_specs):
                        raise ValueError(
                            f"color_key length ({len(color_specs)}) is smaller than unique categories ({n_cats})"
                        )
                else:
                    cyc = Cycle(rc["cycle"])
                    color_specs = [cyc.color_at(i) for i in range(max(n_cats, 1))]

            rgba_colors: list[tuple[int, int, int, int]] = []
            for spec in color_specs:
                r, g, b, a = parse_color_rgba(spec)
                rgba_colors.append(
                    (
                        round(r * 255.0),
                        round(g * 255.0),
                        round(b * 255.0),
                        round(a * 255.0),
                    )
                )

            _cmin, _cmax, total_binned, cat_cmap, series_idx, _ = (
                self._handle.add_datashade_categorical(
                    self._id,
                    x_in,
                    y_in,
                    codes,
                    rgba_colors,
                    nx=eff_nx,
                    ny=eff_ny,
                    x_range=eff_xrange,
                    y_range=eff_yrange,
                    how=str(eff_how),
                    spread_px=eff_spread,
                    dynspread=bool(dynspread),
                    alpha=float(alpha),
                    min_alpha=float(min_alpha),
                    zorder=eff_zorder,
                    label=label,
                )
            )
            n_pal = max(len(rgba_colors), 1)
            mappable = Mappable(
                cat_cmap,
                0.0,
                float(n_pal),
                self._id,
                levels=[float(i) for i in range(n_pal + 1)],
            )
            mappable.total_binned = int(total_binned)
            self._datashade_layers.append(
                {
                    "mode": "categorical",
                    "x": x_in,
                    "y": y_in,
                    "codes": codes,
                    "rgba_colors": rgba_colors,
                    "nx": eff_nx,
                    "ny": eff_ny,
                    "x_range": eff_xrange,
                    "y_range": eff_yrange,
                    "how": str(eff_how),
                    "spread": eff_spread,
                    "dynspread": bool(dynspread),
                    "alpha": float(alpha),
                    "min_alpha": float(min_alpha),
                    "zorder": eff_zorder,
                    "label": label,
                    "series_index": int(series_idx),
                    "mappable": mappable,
                }
            )
            if self._figure is not None and hasattr(self._figure, "_datashade_axes"):
                self._figure._datashade_axes[self._id] = self
            self._last_mappable = mappable
            self._maybe_add_guides(
                mappable,
                colorbar=colorbar,
                colorbar_kw=colorbar_kw,
                legend=legend,
                legend_kw=legend_kw,
            )
            return mappable

        resolved_cmap = self._register_cmap(cmap)
        if kind_norm in ("points", "point", "scatter"):
            res_vmin, res_vmax, total_binned, cbar_cmap, series_idx, cbar_log_scale = (
                self._handle.add_datashade_points(
                    self._id,
                    x_in,
                    y_in,
                    values=v_in,
                    nx=eff_nx,
                    ny=eff_ny,
                    x_range=eff_xrange,
                    y_range=eff_yrange,
                    vmin=eff_vmin,
                    vmax=eff_vmax,
                    agg=agg_norm,
                    how=str(eff_how),
                    cmap=resolved_cmap,
                    spread_px=eff_spread,
                    dynspread=bool(dynspread),
                    alpha=float(alpha),
                    min_alpha=float(min_alpha),
                    zorder=eff_zorder,
                    label=label,
                )
            )
            mode_tag = "points"
        else:
            res_vmin, res_vmax, total_binned, cbar_cmap, series_idx, cbar_log_scale = (
                self._handle.add_datashade_lines(
                    self._id,
                    x_in,
                    y_in,
                    values=v_in,
                    nx=eff_nx,
                    ny=eff_ny,
                    x_range=eff_xrange,
                    y_range=eff_yrange,
                    vmin=eff_vmin,
                    vmax=eff_vmax,
                    agg=agg_norm,
                    how=str(eff_how),
                    cmap=resolved_cmap,
                    spread_px=eff_spread,
                    dynspread=bool(dynspread),
                    alpha=float(alpha),
                    min_alpha=float(min_alpha),
                    zorder=eff_zorder,
                    label=label,
                )
            )
            mode_tag = "lines"

        m_cmap, m_norm = self._resolve_datashade_mappable_style(
            eff_norm,
            str(eff_how),
            resolved_cmap,
            cbar_cmap,
            bool(cbar_log_scale),
        )
        mappable = Mappable(m_cmap, res_vmin, res_vmax, self._id, norm=m_norm)
        mappable.total_binned = int(total_binned)
        self._datashade_layers.append(
            {
                "mode": mode_tag,
                "x": x_in,
                "y": y_in,
                "values": v_in,
                "nx": eff_nx,
                "ny": eff_ny,
                "x_range": eff_xrange,
                "y_range": eff_yrange,
                "vmin": eff_vmin,
                "vmax": eff_vmax,
                "eff_norm": eff_norm,
                "agg": agg_norm,
                "how": str(eff_how),
                "cmap": resolved_cmap,
                "spread": eff_spread,
                "dynspread": bool(dynspread),
                "alpha": float(alpha),
                "min_alpha": float(min_alpha),
                "zorder": eff_zorder,
                "label": label,
                "series_index": int(series_idx),
                "mappable": mappable,
            }
        )
        if self._figure is not None and hasattr(self._figure, "_datashade_axes"):
            self._figure._datashade_axes[self._id] = self
        self._last_mappable = mappable
        self._maybe_add_guides(
            mappable,
            colorbar=colorbar,
            colorbar_kw=colorbar_kw,
            legend=legend,
            legend_kw=legend_kw,
        )
        return mappable

    def hexbin(
        self,
        x: Any = None,
        y: Any = None,
        *,
        data: Any = None,
        gridsize: int = 20,
        cmap: Any = None,
        colormap: Any = None,
        cmap_kw: dict[str, Any] | None = None,
        vmin: float | None = None,
        vmax: float | None = None,
        vcenter: float | None = None,
        norm: Any = None,
        norm_kw: dict[str, Any] | None = None,
        levels: Any = None,
        values: Any = None,
        discrete: bool | None = None,
        robust: bool | float | tuple[float, float] | None = None,
        symmetric: bool = False,
        positive: bool = False,
        negative: bool = False,
        nozero: bool = False,
        extend: str | None = None,
        alpha: float | None = 1.0,
        label: str | None = None,
        zorder: int | None = None,
        colorbar: Any = None,
        colorbar_kw: dict[str, Any] | None = None,
        legend: Any = None,
        legend_kw: dict[str, Any] | None = None,
        locator: Any = None,
        locator_kw: dict[str, Any] | None = None,
        **extra_kwargs: Any,
    ) -> Mappable:
        r"""Draw a 2D hexagonal binning density plot and return a ``Mappable``.

        Aggregates scattered ``(x, y)`` observations into a regular hexagonal
        tiling of resolution ``gridsize`` and renders each non-empty hexagon
        colored by its point count through ``cmap`` and ``norm``.

        Parameters
        ----------
        x : 1D array-like, str, or None, optional
            Sample x-coordinates (or column name when ``data`` is supplied).
        y : 1D array-like, str, or None, optional
            Sample y-coordinates matching ``x`` (or column name in ``data``).
        data : DataFrame or mapping of str to array-like, optional
            Tabular container resolving column names for ``x`` and ``y``.
        gridsize : int, default 20
            Number of hexagons across the horizontal data span.
        cmap : str, Colormap, or None, optional
            Colormap name or :class:`~plotato.colors.Colormap` instance.
        colormap : str, Colormap, or None, optional
            Long alias for ``cmap`` specifying the colormap.
        cmap_kw : dict of str to Any or None, optional
            Keyword arguments forwarded to :class:`~plotato.colors.Colormap`.
        vmin : float or None, optional
            Lower normalization bound for hexagonal bin counts.
        vmax : float or None, optional
            Upper normalization bound for hexagonal bin counts.
        vcenter : float or None, optional
            Diverging center value for two-slope normalization.
        norm : Normalize, str, or None, optional
            Color normalizer instance or name (e.g. ``'log'``, ``LogNorm``).
        norm_kw : dict of str to Any or None, optional
            Keyword arguments forwarded when building a named ``norm``.
        levels : int, sequence of float, or None, optional
            Discrete color level count or explicit monotonic level boundaries.
        values : sequence of float or None, optional
            UltraPlot alias for discrete color level centers.
        discrete : bool or None, optional
            Whether to quantize bin colors into discrete bands.
        robust : bool, float, or tuple of (float, float) or None, optional
            Compute color limits from robust percentiles.
        symmetric : bool, default False
            Center color limits symmetrically around zero or ``vcenter``.
        positive : bool, default False
            Constrain auto-computed color limits to non-negative values.
        negative : bool, default False
            Constrain auto-computed color limits to non-positive values.
        nozero : bool, default False
            Omit zero from auto-generated discrete levels.
        extend : {'neither', 'min', 'max', 'both'} or None, optional
            Out-of-range colorbar extension arrows.
        alpha : float or None, default 1.0
            Hexagon fill opacity in ``[0, 1]``.
        label : str or None, optional
            Optional legend label for the hexbin layer.
        zorder : int or None, optional
            Drawing order relative to other artists.
        colorbar : bool, str, or None, optional
            If truthy (or location string like ``'r'``), attach a colorbar.
        colorbar_kw : dict of str to Any or None, optional
            Keyword arguments forwarded to ``self.colorbar()``.
        legend : bool, str, or None, optional
            If truthy (or location string like ``'ur'``), attach an axes legend.
        legend_kw : dict of str to Any or None, optional
            Keyword arguments forwarded to ``self.legend()``.
        locator : Locator or str or None, optional
            Optional tick/level locator controlling discrete colorbar ticks.
        locator_kw : dict of str to Any or None, optional
            Keyword arguments forwarded when building ``locator``.
        **extra_kwargs : Any
            Additional hexagonal binning styling keyword arguments.

        Returns
        -------
        Mappable
            Color-mapped handle usable with ``colorbar(...)``.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> rng = np.random.default_rng(5)
        >>> x = rng.normal(0.0, 1.1, size=3000)
        >>> y = 0.5 * x + rng.normal(0.0, 0.9, size=3000)
        >>> fig, ax = plt.subplots(refwidth=4.0, refheight=3.4)
        >>> m = ax.hexbin(x, y, gridsize=22, cmap="inferno", colorbar="r",
        ...               colorbar_kw={"label": "Bin count ($N$)"})
        >>> ax.format(xlabel="Coordinate ($x$)", ylabel="Coordinate ($y$)")
        >>> fig.save("hexbin_density.svg")
        """
        _is_explicit_seq_levels = levels is not None and not isinstance(
            levels, (int, float, np.number, bool)
        )
        if _is_explicit_seq_levels and any(
            v is not None and v is not False
            for v in (symmetric, positive, negative, nozero, locator, locator_kw)
        ):
            import warnings as _warnings

            _warnings.warn(
                "Ignoring level-generation arguments because explicit 'levels' were provided.",
                UserWarning,
                stacklevel=2,
            )
        gx, gy = extract_xy(data=data, x=x, y=y)
        if gx is None or gy is None:
            raise ValueError("hexbin() requires x and y data")
        x_num, x_cats, x_dt = to_numeric_or_categorical(gx)
        y_num, y_cats, y_dt = to_numeric_or_categorical(gy)
        self._apply_auto_axis_types(x_cats, y_cats, x_dt, y_dt)

        raw_cmap = cmap if cmap is not None else colormap
        resolved_cmap = self._register_cmap(raw_cmap, cmap_kw=cmap_kw)
        eff_norm: Any = norm
        if eff_norm is not None and norm_kw:
            eff_norm = _resolve_norm(eff_norm, **norm_kw)
        elif isinstance(eff_norm, str):
            eff_norm = _resolve_norm(eff_norm)
        vmin, vmax = self._apply_norm_and_bounds(eff_norm, vmin, vmax)
        eff_vmin, eff_vmax = self._handle.add_hexbin(
            self._id,
            x_num,
            y_num,
            gridsize=int(gridsize),
            colormap=resolved_cmap,
            vmin=vmin,
            vmax=vmax,
            norm=_unwrap_plotato_spec(eff_norm) if eff_norm is not None else None,
            alpha=1.0 if alpha is None else float(alpha),
            label=label,
            zorder=zorder,
        )
        mappable = self._resolve_2d_style(
            np.array([eff_vmin, eff_vmax], dtype=np.float64),
            cmap=resolved_cmap,
            norm=eff_norm,
            levels=levels,
            values_centers=values,
            discrete=discrete,
            vmin=vmin if vmin is not None else eff_vmin,
            vmax=vmax if vmax is not None else eff_vmax,
            vcenter=vcenter,
            robust=robust,
            symmetric=symmetric,
            positive=positive,
            negative=negative,
            nozero=nozero,
            extend=extend,
            default_discrete=False,
        )
        self._maybe_add_guides(
            mappable,
            colorbar=colorbar,
            colorbar_kw=colorbar_kw,
            legend=legend,
            legend_kw=legend_kw,
        )
        return mappable

    def streamplot(
        self,
        *args: Any,
        x: Any = None,
        y: Any = None,
        u: Any = None,
        v: Any = None,
        density: float = 1.0,
        linewidth: float | tuple[float, float] | Any = None,
        lw: float | tuple[float, float] | Any = None,
        vary_linewidth: bool = False,
        linewidth_range: tuple[float, float] | None = None,
        color: str | None = None,
        c: str | None = None,
        cmap: Any = None,
        colormap: Any = None,
        cmap_kw: dict[str, Any] | None = None,
        vmin: float | None = None,
        vmax: float | None = None,
        vcenter: float | None = None,
        norm: Any = None,
        norm_kw: dict[str, Any] | None = None,
        levels: Any = None,
        values: Any = None,
        discrete: bool | None = None,
        robust: bool | float | tuple[float, float] | None = None,
        symmetric: bool = False,
        positive: bool = False,
        negative: bool = False,
        nozero: bool = False,
        extend: str | None = None,
        arrowsize: float | None = None,
        arrow_size: float = 4.0,
        alpha: float = 1.0,
        label: str | None = None,
        zorder: int | None = None,
        colorbar: Any = None,
        colorbar_kw: dict[str, Any] | None = None,
        legend: Any = None,
        legend_kw: dict[str, Any] | None = None,
    ) -> Mappable | Axes:
        r"""Draw continuous streamlines of a 2D vector field ``(u, v)``.

        Integrates streamlines across a regular 2D grid with automatic density
        spacing and tangent arrowheads. On geographic axes, integrates
        pole-safely via 4th-order Runge-Kutta (RK4) on the unit sphere with
        antimeridian and pole continuity.

        Parameters
        ----------
        *args : Any
            Positional ``(u, v)`` or ``(x, y, u, v)`` regular grid coordinate
            and velocity component arrays.
        x : 1D or 2D array-like or None, optional
            Grid x-coordinates (1D of length ``Nx`` or 2D meshgrid).
        y : 1D or 2D array-like or None, optional
            Grid y-coordinates (1D of length ``Ny`` or 2D meshgrid).
        u : 2D array-like or None, optional
            Horizontal velocity component ``u(y, x)``.
        v : 2D array-like or None, optional
            Vertical velocity component ``v(y, x)`` matching ``u.shape``.
        density : float, default 1.0
            Streamline seeding density multiplier controlling curve spacing.
        linewidth : float, tuple of (float, float), or 2D array-like, optional
            Uniform stroke width in points, ``(min_lw, max_lw)`` range scaled
            by speed, or 2D array matching ``u.shape``.
        lw : float, tuple of (float, float), or 2D array-like, optional
            Short alias for ``linewidth`` specifying streamline thickness.
        vary_linewidth : bool, default False
            If ``True``, modulate streamline stroke width smoothly by local
            flow speed.
        linewidth_range : tuple of (float, float) or None, optional
            Explicit ``(min_lw, max_lw)`` point range used when
            ``vary_linewidth=True``.
        color : str or None, optional
            Uniform streamline stroke color (ignored when ``cmap`` is used).
        c : str or None, optional
            Short alias for ``color``.
        cmap : str, Colormap, or None, optional
            Colormap coloring streamlines by local flow speed.
        colormap : str, Colormap, or None, optional
            Long alias for ``cmap`` specifying the colormap.
        cmap_kw : dict of str to Any or None, optional
            Keyword arguments forwarded to :class:`~plotato.colors.Colormap`.
        vmin : float or None, optional
            Lower speed normalization bound when color-mapping.
        vmax : float or None, optional
            Upper speed normalization bound when color-mapping.
        vcenter : float or None, optional
            Diverging midpoint for two-slope speed normalization.
        norm : Normalize, str, or None, optional
            Color normalizer instance or name applied to flow speeds.
        norm_kw : dict of str to Any or None, optional
            Keyword arguments forwarded when building a named ``norm``.
        levels : int, sequence of float, or None, optional
            Discrete color level count or explicit monotonic thresholds.
        values : sequence of float or None, optional
            UltraPlot alias for discrete color level centers.
        discrete : bool or None, optional
            Whether to quantize streamline speed colors into discrete bands.
        robust : bool, float, or tuple of (float, float) or None, optional
            Derive speed color limits from robust percentiles.
        symmetric : bool, default False
            Center color limits symmetrically around zero or ``vcenter``.
        positive : bool, default False
            Constrain color limits to non-negative speeds.
        negative : bool, default False
            Constrain color limits to non-positive values.
        nozero : bool, default False
            Omit zero from auto-generated discrete levels.
        extend : {'neither', 'min', 'max', 'both'} or None, optional
            Out-of-range colorbar extension arrows.
        arrowsize : float or None, optional
            Matplotlib-style alias overriding ``arrow_size``.
        arrow_size : float, default 4.0
            Direction arrowhead size in points along streamlines.
        alpha : float, default 1.0
            Streamline opacity in ``[0, 1]``.
        label : str or None, optional
            Optional legend label for the streamline layer.
        zorder : int or None, optional
            Drawing order relative to other artists.
        colorbar : bool, str, or None, optional
            If truthy (or location string like ``'r'``), attach a colorbar when
            streamlines are color-mapped.
        colorbar_kw : dict of str to Any or None, optional
            Keyword arguments forwarded to ``self.colorbar()``.
        legend : bool, str, or None, optional
            If truthy (or location string like ``'ur'``), attach an axes legend.
        legend_kw : dict of str to Any or None, optional
            Keyword arguments forwarded to ``self.legend()``.

        Returns
        -------
        Mappable or Axes
            :class:`~plotato.axes.Mappable` when colored by ``cmap``, otherwise
            this :class:`~plotato.axes.Axes`.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> x = np.linspace(-2.5, 2.5, 32)
        >>> y = np.linspace(-2.5, 2.5, 32)
        >>> X, Y = np.meshgrid(x, y)
        >>> U = -1.0 - X ** 2 + Y
        >>> V = 1.0 + X - Y ** 2
        >>> fig, ax = plt.subplots(refwidth=4.0, refheight=3.4)
        >>> ax.streamplot(X, Y, U, V, density=1.1, cmap="viridis", vary_linewidth=True, colorbar="r",
        ...               colorbar_kw={"label": "Flow speed ($|\\mathbf{u}|$)"})
        >>> ax.format(xlabel="Position ($x$)", ylabel="Position ($y$)")
        >>> fig.save("streamplot_phase_portrait.svg")
        """
        if len(args) == 2:
            u, v = args[0], args[1]
        elif len(args) == 4:
            x, y, u, v = args[0], args[1], args[2], args[3]
        elif len(args) != 0 or u is None or v is None:
            raise TypeError("streamplot() expects (U, V) or (X, Y, U, V)")

        u_arr = np.asarray(u, dtype=np.float64)
        v_arr = np.asarray(v, dtype=np.float64)
        if x is None:
            x_arr = np.arange(u_arr.shape[1], dtype=np.float64)
        else:
            x_arr = np.asarray(x, dtype=np.float64)
        if y is None:
            y_arr = np.arange(u_arr.shape[0], dtype=np.float64)
        else:
            y_arr = np.asarray(y, dtype=np.float64)
        raw_cmap = cmap if cmap is not None else colormap
        raw_color = color if color is not None else c
        resolved_color: str | None = None
        color_field: np.ndarray | None = None
        if raw_color is not None:
            if isinstance(raw_color, str):
                resolved_color = raw_color
            elif (
                isinstance(raw_color, (tuple, list))
                and len(raw_color) in (3, 4)
                and all(isinstance(v, (int, float, np.number)) for v in raw_color)
            ):
                resolved_color = rgba_to_hex(
                    tuple(float(v) for v in raw_color),
                    include_alpha=(len(raw_color) == 4),
                )
            else:
                color_field = np.asarray(raw_color, dtype=np.float64)

        raw_lw = linewidth if linewidth is not None else lw
        resolved_lw: float | None = None
        resolved_lw_range: tuple[float, float] | None = (
            (float(linewidth_range[0]), float(linewidth_range[1]))
            if linewidth_range is not None
            else None
        )
        resolved_lw_field: np.ndarray | None = None
        if raw_lw is not None:
            if isinstance(raw_lw, (int, float, np.number)):
                resolved_lw = float(raw_lw)
            elif (
                isinstance(raw_lw, tuple)
                and len(raw_lw) == 2
                and all(isinstance(val, (int, float, np.number)) for val in raw_lw)
            ):
                resolved_lw_range = (float(raw_lw[0]), float(raw_lw[1]))
            else:
                lw_arr = np.asarray(raw_lw, dtype=np.float64)
                if lw_arr.ndim == 0:
                    resolved_lw = float(lw_arr.item())
                elif lw_arr.shape == u_arr.shape:
                    resolved_lw_field = lw_arr
                else:
                    raise ValueError(
                        f"streamplot() linewidth array shape {lw_arr.shape} != U/V shape {u_arr.shape}"
                    )
        if vary_linewidth and resolved_lw_range is None and resolved_lw_field is None:
            base = resolved_lw if resolved_lw is not None else 1.1
            resolved_lw_range = (max(0.35, 0.45 * base), max(1.2, 2.2 * base))

        resolved_arrow = (
            float(arrowsize) if arrowsize is not None else float(arrow_size)
        )

        mappable: Mappable | None = None
        if raw_cmap is not None or cmap_kw or color_field is not None:
            field_vals = (
                color_field if color_field is not None else np.hypot(u_arr, v_arr)
            )
            mappable = self._resolve_2d_style(
                field_vals,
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
            resolved_cmap: str | None = mappable.colormap
        else:
            resolved_cmap = None

        self._handle.add_streamplot(
            self._id,
            x_arr,
            y_arr,
            u_arr,
            v_arr,
            density=float(density),
            color=resolved_color,
            colormap=resolved_cmap,
            linewidth=resolved_lw,
            arrow_size=resolved_arrow,
            alpha=float(alpha),
            label=label,
            zorder=zorder,
            vmin=float(mappable.vmin) if mappable is not None else vmin,
            vmax=float(mappable.vmax) if mappable is not None else vmax,
            linewidth_range=resolved_lw_range,
            linewidth_field=resolved_lw_field,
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
        return self

    stream = streamplot

    def heatmap(self, data: Any, **kwargs: Any) -> Mappable:
        r"""Draw a 2D matrix heatmap with optional cell annotations and tick labels.

        Convenience method delegating to :func:`plotato.plot_types.heatmap`
        with automatic WCAG-contrasting cell text and optional colorbar.

        Parameters
        ----------
        data : 2D array-like or DataFrame
            Numeric matrix of shape ``(nrows, ncols)`` to color-map (DataFrame
            index and columns supply default tick labels).
        **kwargs : Any
            Additional options forwarded to :func:`plotato.plot_types.heatmap`,
            including ``xlabels``, ``ylabels``, ``cmap``, ``vmin``, ``vmax``,
            ``annot``, ``fmt``, ``cbar``, ``colorbar``, ``origin``, ``norm``,
            and ``colorbar_kw``.

        Returns
        -------
        Mappable
            Color-mapped heatmap handle usable with ``colorbar(...)``.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> rng = np.random.default_rng(2)
        >>> mat = rng.normal(0.0, 1.0, size=(5, 5))
        >>> corr = np.corrcoef(mat)
        >>> names = ["S1", "S2", "S3", "S4", "S5"]
        >>> fig, ax = plt.subplots(refwidth=3.8, refheight=3.4)
        >>> ax.heatmap(corr, xlabels=names, ylabels=names, cmap="RdBu_r", vmin=-1.0, vmax=1.0, annot=True, cbar=True)
        >>> ax.format(title="Sample Correlation Matrix")
        >>> fig.save("ax_heatmap_corr.svg")
        """
        labels_kw = kwargs.pop("labels_kw", None)
        labels_arg = kwargs.get("labels", None)
        annot_arg = kwargs.get("annot", True)
        want_labels = bool(labels_arg) if labels_arg is not None else bool(annot_arg)
        fmt_arg = kwargs.get("fmt", None)
        annot_fs = float(kwargs.get("annot_fontsize", 7.5))
        eff_alpha = float(kwargs.get("alpha", 1.0))
        origin_arg = str(kwargs.get("origin", "lower")).strip().lower()

        call_kw = dict(kwargs)
        if want_labels:
            call_kw["annot"] = False
            call_kw["labels"] = False
        mappable = _plot_types.heatmap(self, data, **call_kw)
        if want_labels:
            arr = np.asarray(data, dtype=np.float64)
            nrows, ncols = arr.shape
            x_centers = np.arange(ncols, dtype=np.float64)
            y_centers = (
                np.arange(nrows, dtype=np.float64)
                if origin_arg == "lower"
                else np.arange(nrows - 1, -1, -1, dtype=np.float64)
            )
            self._annotate_2d_cells(
                arr,
                x_centers,
                y_centers,
                mappable,
                alpha=eff_alpha,
                fmt=fmt_arg,
                default_fontsize=annot_fs,
                labels=labels_arg if labels_arg is not None else True,
                labels_kw=labels_kw,
            )
        return mappable

    def curved_quiver(self, x: Any, y: Any, u: Any, v: Any, **kwargs: Any) -> Any:
        r"""Draw curved streamline-following vector arrows for a 2D flow field.

        Convenience method delegating to :func:`plotato.extra_plots.curved_quiver`
        using 4th-order Runge-Kutta streamline integration.

        Parameters
        ----------
        x : 1D or 2D array-like
            Grid x-coordinates (1D vector or 2D meshgrid) or 1D scattered x
            positions.
        y : 1D or 2D array-like
            Grid y-coordinates (1D vector or 2D meshgrid) or 1D scattered y
            positions.
        u : 1D or 2D array-like
            Horizontal vector component ``u(x, y)``.
        v : 1D or 2D array-like
            Vertical vector component ``v(x, y)`` matching ``u``.
        **kwargs : Any
            Additional options forwarded to
            :func:`plotato.extra_plots.curved_quiver`, including ``density``,
            ``color``, ``C``, ``cmap``, ``linewidth``, ``arrow_size``,
            ``scale``, ``grains``, and ``colorbar``.

        Returns
        -------
        Mappable or Axes
            Color-mapped handle when arrows are colormapped, otherwise this
            :class:`~plotato.axes.Axes`.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> x = np.linspace(-2.0, 2.0, 22)
        >>> y = np.linspace(-2.0, 2.0, 22)
        >>> X, Y = np.meshgrid(x, y)
        >>> U = -Y * np.exp(-0.2 * (X ** 2 + Y ** 2))
        >>> V = X * np.exp(-0.2 * (X ** 2 + Y ** 2))
        >>> fig, ax = plt.subplots(refwidth=3.8, refheight=3.4)
        >>> ax.curved_quiver(X, Y, U, V, C=np.hypot(U, V), cmap="viridis", density=1.1, colorbar=True)
        >>> ax.format(xlabel="East ($x$, m)", ylabel="North ($y$, m)", aspect="equal")
        >>> fig.save("ax_curved_quiver_eddy.svg")
        """
        from . import extra_plots as _extra_plots

        return _extra_plots.curved_quiver(self, x, y, u, v, **kwargs)

    def spy(self, Z: Any, **kwargs: Any) -> Axes:
        r"""Plot the sparsity pattern of a 2D dense array or SciPy-like sparse matrix.

        Convenience method delegating to :func:`plotato.extra_plots.spy`.

        Parameters
        ----------
        Z : 2D array-like or SciPy-like sparse matrix
            Matrix whose entries with ``abs(val) > precision`` are marked on a
            matrix-indexed grid.
        **kwargs : Any
            Options forwarded to :func:`plotato.extra_plots.spy`, including
            ``precision``, ``markersize``, ``color``, and ``aspect``.

        Returns
        -------
        Axes
            This axes for chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> n = 20
        >>> M = np.eye(n) + np.diag(np.ones(n - 1), 1) + np.diag(np.ones(n - 1), -1)
        >>> fig, ax = plt.subplots(refwidth=3.4, refheight=3.4)
        >>> ax.spy(M, markersize=5.0, color="#0f766e")
        >>> ax.format(xlabel="Column ($j$)", ylabel="Row ($i$)", title="Tridiagonal Matrix")
        >>> fig.save("ax_spy_tridiagonal.svg")
        """
        from . import extra_plots as _extra_plots

        return _extra_plots.spy(self, Z, **kwargs)

    def matshow(self, Z: Any, **kwargs: Any) -> Mappable:
        r"""Display a 2D matrix as a raster with top-left origin and equal aspect.

        Convenience method delegating to :func:`plotato.extra_plots.matshow`.

        Parameters
        ----------
        Z : 2D array-like
            Numeric 2D matrix of shape ``(nrows, ncols)`` displayed with row
            ``0`` at the top edge.
        **kwargs : Any
            Options forwarded to :func:`plotato.extra_plots.matshow`, including
            ``cmap``, ``vmin``, ``vmax``, ``aspect``, and ``colorbar``.

        Returns
        -------
        Mappable
            Color-mapped handle returned by :meth:`imshow`.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> i = np.arange(12, dtype=float)
        >>> K = np.exp(-0.15 * (i[:, None] - i[None, :]) ** 2)
        >>> fig, ax = plt.subplots(refwidth=3.6, refheight=3.4)
        >>> ax.matshow(K, cmap="viridis", colorbar=True)
        >>> ax.format(xlabel="Column ($j$)", ylabel="Row ($i$)", title="Gaussian Kernel Matrix")
        >>> fig.save("ax_matshow_kernel.svg")
        """
        from . import extra_plots as _extra_plots

        return _extra_plots.matshow(self, Z, **kwargs)

    def triplot(self, *args: Any, data: Any = None, **kwargs: Any) -> Axes:
        r"""Draw an unstructured 2D triangular mesh wireframe.

        Accepts ``(x, y[, triangles[, fmt]])`` or a triangulation object
        exposing ``.x``, ``.y``, and ``.triangles``, automatically computing a
        Delaunay triangulation when ``triangles`` is omitted.

        Parameters
        ----------
        *args : Any
            Positional ``(x, y[, triangles[, fmt]])`` vertex arrays and
            optional connectivity/format string, or ``(triangulation[, fmt])``.
        data : DataFrame or mapping of str to array-like, optional
            Optional container resolving string keys for ``x`` and ``y``.
        **kwargs : Any
            Wireframe styling options forwarded to
            :func:`plotato.extra_plots.triplot`, including ``color``,
            ``linewidth``, ``alpha``, ``linestyle``, and ``label``.

        Returns
        -------
        Axes
            This axes for chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> rng = np.random.default_rng(7)
        >>> theta = np.linspace(0.0, 2.0 * np.pi, 14, endpoint=False)
        >>> x = np.concatenate([np.cos(theta), rng.uniform(-0.6, 0.6, 14)])
        >>> y = np.concatenate([np.sin(theta), rng.uniform(-0.6, 0.6, 14)])
        >>> fig, ax = plt.subplots(refwidth=3.6, refheight=3.6)
        >>> ax.triplot(x, y, color="#1d4ed8", linewidth=0.8)
        >>> ax.format(xlabel="Coordinate ($x$)", ylabel="Coordinate ($y$)", aspect="equal")
        >>> fig.save("ax_triplot_mesh.svg")
        """
        from . import extra_plots as _extra_plots

        eff_args = list(args)
        if data is not None:
            eff_args = [
                data[a] if (isinstance(a, str) and a in data) else a for a in eff_args
            ]

        x: Any = None
        y: Any = None
        triangles: Any = kwargs.pop("triangles", None)
        fmt: str | None = None

        if (
            len(eff_args) >= 1
            and hasattr(eff_args[0], "x")
            and hasattr(eff_args[0], "y")
            and hasattr(eff_args[0], "triangles")
        ):
            tri_obj = eff_args[0]
            x, y, triangles = tri_obj.x, tri_obj.y, tri_obj.triangles
            if len(eff_args) >= 2 and isinstance(eff_args[1], str):
                fmt = eff_args[1]
        elif len(eff_args) == 2:
            x, y = eff_args[0], eff_args[1]
        elif len(eff_args) == 3:
            x, y = eff_args[0], eff_args[1]
            if isinstance(eff_args[2], str):
                fmt = eff_args[2]
            else:
                triangles = eff_args[2]
        elif len(eff_args) >= 4:
            x, y, triangles = eff_args[0], eff_args[1], eff_args[2]
            if isinstance(eff_args[3], str):
                fmt = eff_args[3]
        else:
            raise TypeError(
                f"triplot() expected (x, y, ...) or (triangulation, ...), got {len(eff_args)} args"
            )

        if fmt is not None:
            f_col, f_mk, f_ls = _parse_mpl_fmt(fmt)
            if f_col is not None and "color" not in kwargs and "c" not in kwargs:
                kwargs["color"] = f_col
            if f_mk is not None and "marker" not in kwargs:
                kwargs["marker"] = f_mk
            if f_ls is not None and "linestyle" not in kwargs and "ls" not in kwargs:
                kwargs["linestyle"] = f_ls

        return _extra_plots.triplot(self, x, y, triangles, **kwargs)

    def clabel(self, cs: Any = None, **kwargs: Any) -> Axes:
        r"""Place inline numeric labels along computed contour isolines.

        Works with both Cartesian contours (:meth:`contour` / :meth:`contourf`)
        and unstructured triangular contours (:meth:`tricontour` /
        :meth:`tricontourf`), delegating to :func:`plotato.extra_plots.clabel`.

        Parameters
        ----------
        cs : Mappable, tuple of (X, Y, Z), or None, optional
            Contour mappable returned by ``contour`` / ``tricontour``, an
            explicit ``(X, Y, Z)`` tuple, or ``None`` to label the most recent
            contour layer on this axes.
        **kwargs : Any
            Labeling options forwarded to :func:`plotato.extra_plots.clabel`,
            including ``levels``, ``fmt``, ``fontsize``, ``colors``, ``color``,
            ``inline_spacing``, and ``border``.

        Returns
        -------
        Axes
            This axes for chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> x = np.linspace(-2.5, 2.5, 48)
        >>> y = np.linspace(-2.5, 2.5, 48)
        >>> X, Y = np.meshgrid(x, y)
        >>> Z = np.exp(-0.4 * (X ** 2 + Y ** 2))
        >>> fig, ax = plt.subplots(refwidth=3.8, refheight=3.4)
        >>> cs = ax.contour(X, Y, Z, levels=6, cmap="viridis")
        >>> ax.clabel(cs, fmt="{:.2f}", fontsize=7.5)
        >>> ax.format(xlabel="Position ($x$, m)", ylabel="Position ($y$, m)")
        >>> fig.save("ax_clabel_gaussian.svg")
        """
        from . import extra_plots as _extra_plots

        target = (
            cs
            if cs is not None
            else (
                self._last_contour_data
                if self._last_contour_data is not None
                else self._last_tricontour_data
            )
        )
        kw = dict(kwargs)
        kw.pop("weight", None)
        kw.pop("fontweight", None)
        if "size" in kw and "fontsize" not in kw:
            kw["fontsize"] = kw.pop("size")
        else:
            kw.pop("size", None)
        if "fontsize" in kw and isinstance(kw["fontsize"], str):
            kw["fontsize"] = _coerce_fontsize_pt(kw["fontsize"])
        return _extra_plots.clabel(self, target, **kw)

    def quiverkey(self, *args: Any, **kwargs: Any) -> Axes:
        r"""Draw a calibrated reference quiver arrow and magnitude label key on the axes.

        Supports both ``ax.quiverkey(X, Y, U, label, ...)`` and Matplotlib's
        5-argument form ``ax.quiverkey(Q, X, Y, U, label, ...)``.

        Parameters
        ----------
        *args : Any
            Either ``(X, Y, U, label)`` or ``(Q, X, Y, U, label)`` specifying
            the anchor position ``(X, Y)``, reference vector speed ``U``, and
            descriptive text ``label``.
        **kwargs : Any
            Options forwarded to :func:`plotato.extra_plots.quiverkey`,
            including ``coordinates``, ``color``, ``angle``, ``labelpos``,
            ``fontproperties``, and ``scale``.

        Returns
        -------
        Axes
            This axes for chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> x = np.linspace(0.0, 5.0, 9)
        >>> y = np.linspace(0.0, 4.0, 7)
        >>> X, Y = np.meshgrid(x, y)
        >>> U = 6.0 + np.cos(X)
        >>> V = 1.5 * np.sin(Y)
        >>> fig, ax = plt.subplots(refwidth=4.4, refheight=3.0)
        >>> q = ax.quiver(X, Y, U, V, color="#0f172a")
        >>> ax.quiverkey(q, 0.80, 0.92, 6.0, "6 m/s", labelpos="E")
        >>> ax.format(xlabel="East ($x$, km)", ylabel="North ($y$, km)")
        >>> fig.save("ax_quiverkey_wind.svg")
        """
        from . import extra_plots as _extra_plots

        if len(args) == 5:
            _, x_pos, y_pos, u_val, label = args
            return _extra_plots.quiverkey(self, x_pos, y_pos, u_val, label, **kwargs)
        return _extra_plots.quiverkey(self, *args, **kwargs)

    def barbs(
        self,
        *args: Any,
        color: str | None = None,
        c: Any = None,
        cmap: Any = None,
        colormap: Any = None,
        cmap_kw: dict[str, Any] | None = None,
        norm: Any = None,
        norm_kw: dict[str, Any] | None = None,
        levels: Any = None,
        values: Any = None,
        discrete: bool | None = None,
        vmin: float | None = None,
        vmax: float | None = None,
        vcenter: float | None = None,
        robust: bool | float | tuple[float, float] | None = None,
        symmetric: bool = False,
        positive: bool = False,
        negative: bool = False,
        nozero: bool = False,
        extend: str | None = None,
        length: float = 14.0,
        length_pt: float | None = None,
        linewidth: float | None = None,
        lw: float | None = None,
        barb_increments: Mapping[str, float] | tuple[float, float, float] | None = None,
        increments: Mapping[str, float] | tuple[float, float, float] | None = None,
        flip_barb: bool | Any = None,
        alpha: float = 1.0,
        label: str | None = None,
        zorder: int | None = None,
        colorbar: Any = None,
        colorbar_kw: dict[str, Any] | None = None,
        legend: Any = None,
        legend_kw: dict[str, Any] | None = None,
    ) -> Mappable | Axes:
        r"""Plot WMO meteorological wind barbs with optional color-mapping and hemisphere auto-flip.

        Draws standard meteorological staff-and-feather wind barbs encoding
        half-barbs, full-barbs, and pennants (default WMO 5 / 10 / 50 knots).
        On geographic axes, feather orientation flips automatically for
        Southern Hemisphere latitudes unless explicitly overridden.

        Parameters
        ----------
        *args : Any
            Positional ``(U, V)``, ``(U, V, C)``, ``(X, Y, U, V)``, or
            ``(X, Y, U, V, C)`` grid coordinates, wind components, and optional
            scalar color field.
        color : str or None, optional
            Uniform barb stroke color (ignored when color-mapping).
        c : array-like of float or str or None, optional
            Scalar array mapped via ``cmap``, or uniform color string.
        cmap : str, Colormap, or None, optional
            Colormap mapping ``c`` (or wind speed) to barb colors.
        colormap : str, Colormap, or None, optional
            Long alias for ``cmap`` specifying the colormap.
        cmap_kw : dict of str to Any or None, optional
            Keyword arguments forwarded to :class:`~plotato.colors.Colormap`.
        norm : Normalize, str, or None, optional
            Color normalizer instance or name applied to barb scalars.
        norm_kw : dict of str to Any or None, optional
            Keyword arguments forwarded when building a named ``norm``.
        levels : int, sequence of float, or None, optional
            Discrete color level count or explicit monotonic level boundaries.
        values : sequence of float or None, optional
            UltraPlot alias for discrete color level centers.
        discrete : bool or None, optional
            Whether to quantize barb colors into discrete bands.
        vmin : float or None, optional
            Lower normalization bound for barb scalars.
        vmax : float or None, optional
            Upper normalization bound for barb scalars.
        vcenter : float or None, optional
            Diverging center value for two-slope normalization.
        robust : bool, float, or tuple of (float, float) or None, optional
            Compute color limits from robust percentiles.
        symmetric : bool, default False
            Center color limits symmetrically around zero or ``vcenter``.
        positive : bool, default False
            Constrain auto-computed color limits to non-negative values.
        negative : bool, default False
            Constrain auto-computed color limits to non-positive values.
        nozero : bool, default False
            Exclude zero from auto-generated discrete levels.
        extend : {'neither', 'min', 'max', 'both'} or None, optional
            Out-of-range colorbar extension arrows.
        length : float, default 14.0
            Total wind barb staff length in points.
        length_pt : float or None, optional
            Explicit staff length in points overriding ``length``.
        linewidth : float or None, optional
            Barb stroke width in points.
        lw : float or None, optional
            Short alias for ``linewidth`` in points.
        barb_increments : mapping of str to float or tuple of (float, float, float), optional
            Custom ``{'half': 5, 'full': 10, 'flag': 50}`` mapping or
            ``(half, full, flag)`` tuple defining speed increments.
        increments : mapping of str to float or tuple of (float, float, float), optional
            Short alias for ``barb_increments``.
        flip_barb : bool or array-like of bool or None, optional
            Override feather side per barb (auto-flipped for ``lat < 0`` on
            geographic axes when ``None``).
        alpha : float, default 1.0
            Opacity of wind barbs in ``[0, 1]``.
        label : str or None, optional
            Optional legend label for the wind barb layer.
        zorder : int or None, optional
            Drawing order relative to other artists.
        colorbar : bool, str, or None, optional
            If truthy (or location string like ``'r'``), attach a colorbar when
            color-mapped.
        colorbar_kw : dict of str to Any or None, optional
            Keyword arguments forwarded to ``self.colorbar()``.
        legend : bool, str, or None, optional
            If truthy (or location string like ``'ur'``), attach an axes legend.
        legend_kw : dict of str to Any or None, optional
            Keyword arguments forwarded to ``self.legend()``.

        Returns
        -------
        Mappable or Axes
            :class:`~plotato.axes.Mappable` when color-mapped, otherwise this
            :class:`~plotato.axes.Axes`.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> x = np.linspace(0.0, 10.0, 8)
        >>> y = np.linspace(0.0, 8.0, 6)
        >>> X, Y = np.meshgrid(x, y)
        >>> U = 15.0 + 10.0 * np.sin(0.5 * Y)
        >>> V = 8.0 * np.cos(0.4 * X)
        >>> speed = np.hypot(U, V)
        >>> fig, ax = plt.subplots(refwidth=4.4, refheight=3.0)
        >>> ax.barbs(X, Y, U, V, speed, cmap="viridis", colorbar="r",
        ...          colorbar_kw={"label": "Wind speed ($V$, kt)"})
        >>> ax.format(xlabel="East ($x$, km)", ylabel="North ($y$, km)")
        >>> fig.save("barbs_wind_field.svg")
        """
        c_arr: Any = None
        if len(args) in (2, 3):
            u = np.asarray(args[0], dtype=np.float64)
            v = np.asarray(args[1], dtype=np.float64)
            if len(args) == 3:
                c_arr = args[2]
            if u.ndim == 2:
                nrows, ncols = u.shape
                x, y = np.meshgrid(
                    np.arange(ncols, dtype=np.float64),
                    np.arange(nrows, dtype=np.float64),
                )
            else:
                x = np.arange(u.size, dtype=np.float64)
                y = np.zeros_like(x)
        elif len(args) in (4, 5):
            x = np.asarray(args[0], dtype=np.float64)
            y = np.asarray(args[1], dtype=np.float64)
            u = np.asarray(args[2], dtype=np.float64)
            v = np.asarray(args[3], dtype=np.float64)
            if len(args) == 5:
                c_arr = args[4]
            if x.ndim == 1 and y.ndim == 1 and u.ndim == 2:
                if u.shape == (y.size, x.size):
                    x, y = np.meshgrid(x, y)
        else:
            raise TypeError(
                "barbs() expects (U, V), (U, V, C), (X, Y, U, V), or (X, Y, U, V, C)"
            )

        resolved_color: str | None = color
        if c_arr is None and c is not None:
            if isinstance(c, str):
                if resolved_color is None:
                    resolved_color = c
            else:
                c_arr = c

        raw_inc = barb_increments if barb_increments is not None else increments
        resolved_inc: tuple[float, float, float] | None = None
        if raw_inc is not None:
            if isinstance(raw_inc, Mapping):
                half_v = float(raw_inc.get("half", 5.0))
                full_v = float(raw_inc.get("full", 10.0))
                flag_v = float(raw_inc.get("flag", 50.0))
                resolved_inc = (half_v, full_v, flag_v)
            else:
                inc_seq = tuple(float(val) for val in raw_inc)
                if len(inc_seq) != 3:
                    raise ValueError(
                        "barbs() barb_increments must be a dict or 3-tuple (half, full, flag)"
                    )
                resolved_inc = (inc_seq[0], inc_seq[1], inc_seq[2])

        resolved_flip: Any = None
        if flip_barb is not None:
            if isinstance(flip_barb, (bool, np.bool_)):
                resolved_flip = bool(flip_barb)
            else:
                resolved_flip = np.asarray(flip_barb, dtype=np.float64)

        raw_cmap = cmap if cmap is not None else colormap
        mappable: Mappable | None = None
        resolved_c_values: np.ndarray | None = None
        resolved_cmap: str | None = None
        if c_arr is not None or raw_cmap is not None or cmap_kw:
            if c_arr is not None:
                resolved_c_values = np.asarray(c_arr, dtype=np.float64)
                scalar_field = resolved_c_values.ravel()
            else:
                scalar_field = np.hypot(u, v).ravel()
            mappable = self._resolve_2d_style(
                scalar_field,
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
            resolved_cmap = mappable.colormap

        resolved_len = float(length_pt) if length_pt is not None else float(length)
        self._handle.add_barbs(
            self._id,
            x,
            y,
            u,
            v,
            color=resolved_color,
            length_pt=resolved_len,
            linewidth=linewidth if linewidth is not None else lw,
            alpha=float(alpha),
            label=label,
            zorder=zorder,
            increments=resolved_inc,
            flip_barb=resolved_flip,
            c_values=resolved_c_values,
            colormap=resolved_cmap,
            vmin=float(mappable.vmin) if mappable is not None else vmin,
            vmax=float(mappable.vmax) if mappable is not None else vmax,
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
        return self

    def _parse_tri_args(
        self,
        args: tuple[Any, ...],
        *,
        z: Any = None,
        triangles: Any = None,
        data: Any = None,
        facecolors: Any = None,
        allow_levels_pos: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, Any, Any]:
        """Parse Matplotlib/UltraPlot triangular plot positional arguments."""
        eff = list(args)
        if data is not None:
            eff = [data[a] if (isinstance(a, str) and a in data) else a for a in eff]
        if z is not None and isinstance(z, str) and data is not None and z in data:
            z = data[z]

        pos_levels: Any = None
        if (
            len(eff) >= 1
            and hasattr(eff[0], "x")
            and hasattr(eff[0], "y")
            and hasattr(eff[0], "triangles")
        ):
            tri_obj = eff[0]
            x_val, y_val = tri_obj.x, tri_obj.y
            triangles = tri_obj.triangles if triangles is None else triangles
            if len(eff) >= 2:
                z_val = eff[1]
                if allow_levels_pos and len(eff) >= 3:
                    pos_levels = eff[2]
            elif z is not None:
                z_val = z
            elif facecolors is not None:
                z_val = facecolors
            else:
                raise TypeError("Triangular plot requires z values or facecolors")
        elif self._is_ternary and len(eff) >= 4:
            x_val, y_val = self._project_ternary(eff[0], eff[1], eff[2])
            z_val = eff[3]
            if len(eff) >= 5:
                if allow_levels_pos:
                    pos_levels = eff[4]
                elif triangles is None:
                    triangles = eff[4]
        elif len(eff) >= 3:
            x_val, y_val, z_val = eff[0], eff[1], eff[2]
            if len(eff) >= 4:
                if allow_levels_pos:
                    pos_levels = eff[3]
                elif triangles is None:
                    triangles = eff[3]
        else:
            raise TypeError(
                f"Expected (triangulation, z, ...) or (x, y, z, ...), got {len(eff)} positional args"
            )

        if _is_duck_xarray_dataarray(x_val):
            x_val = x_val.values
        if _is_duck_xarray_dataarray(y_val):
            y_val = y_val.values
        if _is_duck_xarray_dataarray(z_val):
            z_val = z_val.values
        return (
            np.asarray(x_val, dtype=np.float64),
            np.asarray(y_val, dtype=np.float64),
            np.asarray(z_val, dtype=np.float64),
            triangles,
            pos_levels,
        )

    def tripcolor(
        self,
        *args: Any,
        z: Any = None,
        triangles: Any = None,
        data: Any = None,
        facecolors: Any = None,
        cmap: Any = None,
        colormap: Any = None,
        colors: Any = None,
        cmap_kw: dict[str, Any] | None = None,
        sequential: bool = False,
        cyclic: bool = False,
        diverging: bool | None = None,
        qualitative: bool = False,
        vmin: float | None = None,
        vmax: float | None = None,
        vcenter: float | None = None,
        norm: Any = None,
        norm_kw: dict[str, Any] | None = None,
        levels: Any = None,
        values: Any = None,
        discrete: bool | None = None,
        robust: bool | float | tuple[float, float] | None = None,
        symmetric: bool = False,
        positive: bool = False,
        negative: bool = False,
        nozero: bool = False,
        extend: str | None = None,
        edgecolor: str | None = None,
        edgecolors: str | None = None,
        edgewidth: float | None = None,
        linewidths: float | None = None,
        inbounds: bool | None = None,
        autoformat: bool = True,
        transform: Any = None,
        alpha: float = 1.0,
        label: str | None = None,
        labels: Any = None,
        zorder: int | None = None,
        colorbar: Any = None,
        colorbar_kw: dict[str, Any] | None = None,
        legend: Any = None,
        legend_kw: dict[str, Any] | None = None,
        **extra_kwargs: Any,
    ) -> Mappable:
        r"""Plot a pseudocolor shading of an unstructured 2D triangular mesh.

        Shades each triangle of an explicit ``(x, y, z, triangles=...)`` or
        auto-Delaunay unstructured mesh by per-vertex or per-triangle scalar
        values ``z`` (or ``facecolors``), returning a :class:`~plotato.axes.Mappable`.

        Parameters
        ----------
        *args : Any
            Positional ``(x, y, z)``, ``(x, y, triangles, z)``, or
            ``(triangulation, z)`` vertex coordinates, optional connectivity,
            and scalar field values.
        z : 1D array-like, str, or None, optional
            Scalar values at vertices (length ``N``) or triangle faces (length
            ``T``), or column name in ``data``.
        triangles : 2D array-like of int of shape ``(T, 3)`` or None, optional
            Zero-based triangle vertex indices; auto-triangulated via Delaunay
            when ``None``.
        data : DataFrame or mapping of str to array-like, optional
            Container resolving string keys for ``x``, ``y``, and ``z``.
        facecolors : 1D array-like of float or None, optional
            Explicit per-triangle scalar values (length ``T``) overriding
            vertex averaging.
        cmap : str, Colormap, or None, optional
            Colormap name or :class:`~plotato.colors.Colormap` instance.
        colormap : str, Colormap, or None, optional
            Long alias for ``cmap`` specifying the colormap.
        colors : sequence of str or None, optional
            Explicit color list constructing a discrete colormap.
        cmap_kw : dict of str to Any or None, optional
            Keyword arguments forwarded to :class:`~plotato.colors.Colormap`.
        sequential : bool, default False
            Force sequential colormap auto-selection.
        cyclic : bool, default False
            Force cyclic colormap auto-selection.
        diverging : bool or None, optional
            Force or disable diverging colormap auto-selection.
        qualitative : bool, default False
            Force qualitative colormap auto-selection.
        vmin : float or None, optional
            Lower normalization bound for scalar values.
        vmax : float or None, optional
            Upper normalization bound for scalar values.
        vcenter : float or None, optional
            Diverging midpoint for two-slope color normalization.
        norm : Normalize, str, or None, optional
            Color normalizer instance or name (e.g. ``'log'``, ``LogNorm``).
        norm_kw : dict of str to Any or None, optional
            Keyword arguments forwarded when building a named ``norm``.
        levels : int, sequence of float, or None, optional
            Discrete level count or explicit monotonic level boundaries.
        values : sequence of float or None, optional
            UltraPlot alias for discrete level centers.
        discrete : bool or None, optional
            Whether to quantize colors into discrete bands.
        robust : bool, float, or tuple of (float, float) or None, optional
            Compute color limits from robust percentiles.
        symmetric : bool, default False
            Center color limits symmetrically around zero or ``vcenter``.
        positive : bool, default False
            Constrain auto-computed color limits to non-negative values.
        negative : bool, default False
            Constrain auto-computed color limits to non-positive values.
        nozero : bool, default False
            Omit zero from auto-generated discrete levels.
        extend : {'neither', 'min', 'max', 'both'} or None, optional
            Out-of-range colorbar extension arrows.
        edgecolor : str or None, optional
            Triangle edge outline color (overridden by ``edgecolors``).
        edgecolors : str or None, optional
            Matplotlib plural alias for ``edgecolor``.
        edgewidth : float or None, optional
            Triangle outline stroke width in points.
        linewidths : float or None, optional
            Matplotlib plural alias for ``edgewidth`` in points.
        inbounds : bool or None, optional
            Restrict color auto-scaling to triangles inside explicit axes
            bounds.
        autoformat : bool, default True
            Automatically apply DataFrame/xarray axis labels.
        transform : Transform or str or None, optional
            Source coordinate transform or geographic CRS.
        alpha : float, default 1.0
            Triangle fill opacity in ``[0, 1]``.
        label : str or None, optional
            Optional legend label for the mesh layer.
        labels : bool, str, or None, optional
            Optional numeric cell label directive (``True`` or format string).
        zorder : int or None, optional
            Drawing order relative to other artists.
        colorbar : bool, str, or None, optional
            If truthy (or location string like ``'r'``), attach a colorbar.
        colorbar_kw : dict of str to Any or None, optional
            Keyword arguments forwarded to ``self.colorbar()``.
        legend : bool, str, or None, optional
            If truthy (or location string like ``'ur'``), attach an axes legend.
        legend_kw : dict of str to Any or None, optional
            Keyword arguments forwarded to ``self.legend()``.
        **extra_kwargs : Any
            Additional unstructured mesh styling keyword arguments.

        Returns
        -------
        Mappable
            Color-mapped handle usable with ``colorbar(...)``.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> rng = np.random.default_rng(12)
        >>> x = rng.uniform(-2.0, 2.0, size=90)
        >>> y = rng.uniform(-2.0, 2.0, size=90)
        >>> z = np.exp(-0.5 * (x ** 2 + y ** 2)) * np.cos(x)
        >>> fig, ax = plt.subplots(refwidth=4.0, refheight=3.4)
        >>> ax.tripcolor(x, y, z, cmap="viridis", edgecolor="#ffffff", edgewidth=0.3, colorbar="r",
        ...              colorbar_kw={"label": "Field ($u$)"})
        >>> ax.format(xlabel="Position ($x$, m)", ylabel="Position ($y$, m)")
        >>> fig.save("tripcolor_fem_field.svg")
        """
        x_arr, y_arr, z_arr, tri_val, _ = self._parse_tri_args(
            args,
            z=z,
            triangles=triangles,
            data=data,
            facecolors=facecolors,
            allow_levels_pos=False,
        )
        mappable = self._resolve_2d_style(
            z_arr,
            cmap=cmap,
            colormap=colormap,
            colors=colors,
            cmap_kw=cmap_kw,
            sequential=sequential,
            cyclic=cyclic,
            diverging=diverging,
            qualitative=qualitative,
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
        mappable._array = z_arr
        self._handle.add_tripcolor(
            self._id,
            x_arr,
            y_arr,
            z_arr,
            triangles=tri_val,
            colormap=mappable.colormap,
            vmin=mappable.vmin,
            vmax=mappable.vmax,
            edgecolor=edgecolor if edgecolor is not None else edgecolors,
            edgewidth=edgewidth if edgewidth is not None else linewidths,
            alpha=float(alpha),
            label=label,
            zorder=zorder,
        )
        self._maybe_add_guides(
            mappable,
            colorbar=colorbar,
            colorbar_kw=colorbar_kw,
            legend=legend,
            legend_kw=legend_kw,
        )
        return mappable

    def tricontour(
        self,
        *args: Any,
        z: Any = None,
        levels: Any = None,
        triangles: Any = None,
        data: Any = None,
        cmap: Any = None,
        colormap: Any = None,
        cmap_kw: dict[str, Any] | None = None,
        color: str | None = None,
        colors: Any = None,
        sequential: bool = False,
        cyclic: bool = False,
        diverging: bool | None = None,
        qualitative: bool = False,
        linestyles: Any = None,
        vmin: float | None = None,
        vmax: float | None = None,
        vcenter: float | None = None,
        norm: Any = None,
        norm_kw: dict[str, Any] | None = None,
        values: Any = None,
        discrete: bool | None = None,
        robust: bool | float | tuple[float, float] | None = None,
        symmetric: bool = False,
        positive: bool = False,
        negative: bool = False,
        nozero: bool = False,
        extend: str | None = None,
        linewidths: float = 1.3,
        linewidth: float | None = None,
        lw: float | None = None,
        labels: bool = False,
        labels_kw: dict[str, Any] | None = None,
        inbounds: bool | None = None,
        autoformat: bool = True,
        transform: Any = None,
        alpha: float = 1.0,
        label: str | None = None,
        zorder: int | None = None,
        colorbar: Any = None,
        colorbar_kw: dict[str, Any] | None = None,
        legend: Any = None,
        legend_kw: dict[str, Any] | None = None,
        **extra_kwargs: Any,
    ) -> Mappable:
        r"""Draw isoline contours on an unstructured 2D triangular mesh.

        Traces linear isolines across triangles of an explicit or auto-Delaunay
        mesh ``(x, y, z)``, supporting colormapped or uniform strokes, custom
        linestyles, and inline contour labels.

        Parameters
        ----------
        *args : Any
            Positional ``(x, y, z[, levels])``, ``(x, y, triangles, z[, levels])``,
            or ``(triangulation, z[, levels])`` arguments.
        z : 1D array-like, str, or None, optional
            Scalar nodal values of length ``N`` (or column name in ``data``).
        levels : int, sequence of float, or None, optional
            Number of automatically chosen levels or explicit monotonic contour
            thresholds.
        triangles : 2D array-like of int of shape ``(T, 3)`` or None, optional
            Zero-based vertex indices per triangle; auto-triangulated via
            Delaunay when ``None``.
        data : DataFrame or mapping of str to array-like, optional
            Container resolving string keys for ``x``, ``y``, and ``z``.
        cmap : str, Colormap, or None, optional
            Colormap mapping contour level values to stroke colors.
        colormap : str, Colormap, or None, optional
            Long alias for ``cmap`` specifying the colormap.
        cmap_kw : dict of str to Any or None, optional
            Keyword arguments forwarded to :class:`~plotato.colors.Colormap`.
        color : str or None, optional
            Uniform stroke color for all triangular isolines.
        colors : str, sequence of str, or None, optional
            Single color or cycling per-level stroke colors.
        sequential : bool, default False
            Force sequential colormap auto-selection.
        cyclic : bool, default False
            Force cyclic colormap auto-selection.
        diverging : bool or None, optional
            Force or disable diverging colormap auto-selection.
        qualitative : bool, default False
            Force qualitative colormap auto-selection.
        linestyles : str, sequence of str, or None, optional
            Line dash style or per-level sequence of dash styles.
        vmin : float or None, optional
            Lower normalization bound for contour levels.
        vmax : float or None, optional
            Upper normalization bound for contour levels.
        vcenter : float or None, optional
            Diverging center value for two-slope normalization.
        norm : Normalize, str, or None, optional
            Color normalizer instance or name (e.g. ``'log'``, ``LogNorm``).
        norm_kw : dict of str to Any or None, optional
            Keyword arguments forwarded when building a named ``norm``.
        values : sequence of float or None, optional
            UltraPlot alias for explicit contour threshold levels.
        discrete : bool or None, optional
            Whether to attach discrete bands to the returned mappable.
        robust : bool, float, or tuple of (float, float) or None, optional
            Compute auto-level bounds from robust percentiles.
        symmetric : bool, default False
            Center auto-computed contour levels symmetrically around zero.
        positive : bool, default False
            Constrain auto-computed levels to positive values.
        negative : bool, default False
            Constrain auto-computed levels to negative values.
        nozero : bool, default False
            Omit zero from auto-generated contour levels.
        extend : {'neither', 'min', 'max', 'both'} or None, optional
            Out-of-range colorbar extension arrows.
        linewidths : float, default 1.3
            Isoline stroke width in points.
        linewidth : float or None, optional
            Singular alias overriding ``linewidths`` in points.
        lw : float or None, optional
            Short alias overriding ``linewidths`` in points.
        labels : bool, default False
            If ``True``, overlay inline numeric contour labels via
            :meth:`clabel`.
        labels_kw : dict of str to Any or None, optional
            Extra keyword arguments forwarded to :meth:`clabel`.
        inbounds : bool or None, optional
            Restrict level auto-ranging to vertices inside explicit axes bounds.
        autoformat : bool, default True
            Automatically apply DataFrame/xarray axis labels.
        transform : Transform or str or None, optional
            Source coordinate transform or geographic CRS.
        alpha : float, default 1.0
            Isoline opacity in ``[0, 1]``.
        label : str or None, optional
            Optional legend label for the contour set.
        zorder : int or None, optional
            Drawing order relative to other artists.
        colorbar : bool, str, or None, optional
            If truthy (or location string like ``'r'``), attach a colorbar.
        colorbar_kw : dict of str to Any or None, optional
            Keyword arguments forwarded to ``self.colorbar()``.
        legend : bool, str, or None, optional
            If truthy (or location string like ``'ur'``), attach an axes legend.
        legend_kw : dict of str to Any or None, optional
            Keyword arguments forwarded to ``self.legend()``.
        **extra_kwargs : Any
            Additional triangular contour keyword arguments.

        Returns
        -------
        Mappable
            Color-mapped contour handle usable with ``clabel(...)`` and
            ``colorbar(...)``.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> rng = np.random.default_rng(14)
        >>> x = rng.uniform(-2.0, 2.0, size=120)
        >>> y = rng.uniform(-2.0, 2.0, size=120)
        >>> z = np.exp(-0.4 * (x ** 2 + y ** 2))
        >>> fig, ax = plt.subplots(refwidth=4.0, refheight=3.4)
        >>> ax.tricontour(x, y, z, levels=8, cmap="plasma", linewidths=1.4, colorbar="r")
        >>> ax.format(xlabel="East ($x$, m)", ylabel="North ($y$, m)")
        >>> fig.save("tricontour_field.svg")
        """
        x_arr, y_arr, z_arr, tri_val, pos_levels = self._parse_tri_args(
            args, z=z, triangles=triangles, data=data, allow_levels_pos=True
        )
        if levels is None and pos_levels is not None:
            levels = pos_levels
        eff_cmap = cmap if cmap is not None else colormap
        if eff_cmap is None and (color is not None or colors is not None):
            eff_cmap = self._resolve_monochrome_contour_cmap(color, colors, linestyles)
        mappable = self._resolve_2d_style(
            z_arr,
            cmap=eff_cmap,
            colormap=None,
            cmap_kw=cmap_kw,
            sequential=sequential,
            cyclic=cyclic,
            diverging=diverging,
            qualitative=qualitative,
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
        eff_levels = mappable.levels if mappable.levels is not None else levels
        eff_lw = (
            linewidth
            if linewidth is not None
            else (lw if lw is not None else linewidths)
        )
        tri_record = {
            "kind": "tricontour",
            "x": x_arr,
            "y": y_arr,
            "z": z_arr,
            "triangles": tri_val,
            "levels": eff_levels,
            "colormap": mappable.colormap,
            "vmin": mappable.vmin,
            "vmax": mappable.vmax,
        }
        self._last_tricontour_data = tri_record
        mappable._tricontour_data = tri_record
        self._handle.add_tricontour(
            self._id,
            x_arr,
            y_arr,
            z_arr,
            triangles=tri_val,
            levels=eff_levels,
            filled=False,
            colormap=mappable.colormap,
            vmin=mappable.vmin,
            vmax=mappable.vmax,
            linewidth=float(eff_lw),
            alpha=float(alpha),
            label=label,
            zorder=zorder,
        )
        if labels:
            self.clabel(mappable, **(dict(labels_kw) if labels_kw is not None else {}))
        self._maybe_add_guides(
            mappable,
            colorbar=colorbar,
            colorbar_kw=colorbar_kw,
            legend=legend,
            legend_kw=legend_kw,
        )
        return mappable

    def tricontourf(
        self,
        *args: Any,
        z: Any = None,
        levels: Any = None,
        triangles: Any = None,
        data: Any = None,
        cmap: Any = None,
        colormap: Any = None,
        colors: Any = None,
        cmap_kw: dict[str, Any] | None = None,
        sequential: bool = False,
        cyclic: bool = False,
        diverging: bool | None = None,
        qualitative: bool = False,
        vmin: float | None = None,
        vmax: float | None = None,
        vcenter: float | None = None,
        norm: Any = None,
        norm_kw: dict[str, Any] | None = None,
        values: Any = None,
        discrete: bool | None = None,
        robust: bool | float | tuple[float, float] | None = None,
        symmetric: bool = False,
        positive: bool = False,
        negative: bool = False,
        nozero: bool = False,
        extend: str | None = None,
        labels: bool = False,
        labels_kw: dict[str, Any] | None = None,
        inbounds: bool | None = None,
        autoformat: bool = True,
        transform: Any = None,
        alpha: float = 1.0,
        label: str | None = None,
        zorder: int | None = None,
        colorbar: Any = None,
        colorbar_kw: dict[str, Any] | None = None,
        legend: Any = None,
        legend_kw: dict[str, Any] | None = None,
        **extra_kwargs: Any,
    ) -> Mappable:
        r"""Draw filled contour bands on an unstructured 2D triangular mesh.

        Computes filled contour polygons between consecutive ``levels`` over an
        explicit or auto-Delaunay triangular grid ``(x, y, z)``, returning a
        discrete :class:`~plotato.axes.Mappable`.

        Parameters
        ----------
        *args : Any
            Positional ``(x, y, z[, levels])``, ``(x, y, triangles, z[, levels])``,
            or ``(triangulation, z[, levels])`` arguments.
        z : 1D array-like, str, or None, optional
            Scalar nodal values of length ``N`` (or column name in ``data``).
        levels : int, sequence of float, or None, optional
            Number of contour intervals or explicit monotonic threshold values.
        triangles : 2D array-like of int of shape ``(T, 3)`` or None, optional
            Zero-based triangle vertex indices; auto-triangulated via Delaunay
            when ``None``.
        data : DataFrame or mapping of str to array-like, optional
            Container resolving string keys for ``x``, ``y``, and ``z``.
        cmap : str, Colormap, or None, optional
            Colormap name or :class:`~plotato.colors.Colormap` instance.
        colormap : str, Colormap, or None, optional
            Long alias for ``cmap`` specifying the colormap.
        colors : sequence of str or None, optional
            Explicit per-band fill colors overriding ``cmap``.
        cmap_kw : dict of str to Any or None, optional
            Keyword arguments forwarded to :class:`~plotato.colors.Colormap`.
        sequential : bool, default False
            Force sequential colormap auto-selection.
        cyclic : bool, default False
            Force cyclic colormap auto-selection.
        diverging : bool or None, optional
            Force or disable diverging colormap auto-selection.
        qualitative : bool, default False
            Force qualitative colormap auto-selection.
        vmin : float or None, optional
            Lower normalization bound for contour levels.
        vmax : float or None, optional
            Upper normalization bound for contour levels.
        vcenter : float or None, optional
            Diverging center value for two-slope normalization.
        norm : Normalize, str, or None, optional
            Color normalizer instance or name (e.g. ``'log'``, ``LogNorm``).
        norm_kw : dict of str to Any or None, optional
            Keyword arguments forwarded when building a named ``norm``.
        values : sequence of float or None, optional
            UltraPlot alias for explicit contour threshold levels.
        discrete : bool or None, optional
            Whether to quantize colorbar ticks/bands discretely.
        robust : bool, float, or tuple of (float, float) or None, optional
            Compute auto-level bounds from robust percentiles.
        symmetric : bool, default False
            Center auto-computed contour levels symmetrically around zero.
        positive : bool, default False
            Constrain auto-computed levels to positive values.
        negative : bool, default False
            Constrain auto-computed levels to negative values.
        nozero : bool, default False
            Omit zero from auto-generated contour levels.
        extend : {'neither', 'min', 'max', 'both'} or None, optional
            Shade out-of-range regions and add matching colorbar extension caps.
        labels : bool, default False
            If ``True``, overlay inline numeric contour labels via
            :meth:`clabel`.
        labels_kw : dict of str to Any or None, optional
            Extra keyword arguments forwarded to :meth:`clabel`.
        inbounds : bool or None, optional
            Restrict level auto-ranging to vertices inside explicit axes bounds.
        autoformat : bool, default True
            Automatically apply DataFrame/xarray axis labels.
        transform : Transform or str or None, optional
            Source coordinate transform or geographic CRS.
        alpha : float, default 1.0
            Fill opacity of contour bands in ``[0, 1]``.
        label : str or None, optional
            Optional legend label for the filled contour layer.
        zorder : int or None, optional
            Drawing order relative to other artists.
        colorbar : bool, str, or None, optional
            If truthy (or location string like ``'r'``), attach a colorbar.
        colorbar_kw : dict of str to Any or None, optional
            Keyword arguments forwarded to ``self.colorbar()``.
        legend : bool, str, or None, optional
            If truthy (or location string like ``'ur'``), attach an axes legend.
        legend_kw : dict of str to Any or None, optional
            Keyword arguments forwarded to ``self.legend()``.
        **extra_kwargs : Any
            Additional filled triangular contour keyword arguments.

        Returns
        -------
        Mappable
            Discrete contour handle usable with ``colorbar(...)``.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> rng = np.random.default_rng(18)
        >>> x = rng.uniform(-2.0, 2.0, size=140)
        >>> y = rng.uniform(-2.0, 2.0, size=140)
        >>> z = np.sin(x) * np.cos(y) + 0.4 * np.exp(-0.5 * (x ** 2 + y ** 2))
        >>> fig, ax = plt.subplots(refwidth=4.0, refheight=3.4)
        >>> ax.tricontourf(x, y, z, levels=10, cmap="viridis", colorbar="r",
        ...                colorbar_kw={"label": "Temperature ($T$, K)"})
        >>> ax.format(xlabel="East ($x$, m)", ylabel="North ($y$, m)")
        >>> fig.save("tricontourf_temp.svg")
        """
        x_arr, y_arr, z_arr, tri_val, pos_levels = self._parse_tri_args(
            args, z=z, triangles=triangles, data=data, allow_levels_pos=True
        )
        if levels is None and pos_levels is not None:
            levels = pos_levels
        mappable = self._resolve_2d_style(
            z_arr,
            cmap=cmap,
            colormap=colormap,
            colors=colors,
            cmap_kw=cmap_kw,
            sequential=sequential,
            cyclic=cyclic,
            diverging=diverging,
            qualitative=qualitative,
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
            default_discrete=True,
        )
        eff_levels = mappable.levels if mappable.levels is not None else levels
        self._handle.add_tricontour(
            self._id,
            x_arr,
            y_arr,
            z_arr,
            triangles=tri_val,
            levels=eff_levels,
            filled=True,
            colormap=mappable.colormap,
            vmin=mappable.vmin,
            vmax=mappable.vmax,
            linewidth=1.0,
            alpha=float(alpha),
            label=label,
            zorder=zorder,
        )
        self._maybe_add_guides(
            mappable,
            colorbar=colorbar,
            colorbar_kw=colorbar_kw,
            legend=legend,
            legend_kw=legend_kw,
        )
        return mappable

    def plot_surface(
        self,
        X: Any,
        Y: Any,
        Z: Any,
        *,
        cmap: Any = None,
        colormap: Any = None,
        vmin: float | None = None,
        vmax: float | None = None,
        norm: Any = None,
        wireframe: bool = False,
        alpha: float = 1.0,
        label: str | None = None,
        facecolors: Any = None,
        shade: Any = None,
        lightsource: Any = None,
        azdeg: float = 315.0,
        altdeg: float = 45.0,
        multidirectional: bool = True,
        vert_exag: float = 1.0,
        blend_mode: str = "soft",
        fraction: float = 1.0,
        colorbar: Any = False,
        colorbar_kw: dict[str, Any] | None = None,
    ) -> Mappable:
        r"""Plot a 3D surface mesh on ``(X, Y, Z)`` with optional hillshading or ``facecolors``.

        Renders a 3D gridded elevation/scalar surface through Plotato's native
        3D mesh Z-buffer. Supports smooth colormap shading, custom per-vertex
        ``facecolors``, or full hillshaded relief draping when ``shade=True``
        or ``lightsource`` is provided.

        Parameters
        ----------
        X : 1D or 2D array-like
            Horizontal x-coordinates matching ``Z.shape`` (or 1D vector of
            length ``ncols``).
        Y : 1D or 2D array-like
            Horizontal y-coordinates matching ``Z.shape`` (or 1D vector of
            length ``nrows``).
        Z : 2D array-like
            Surface height values of shape ``(nrows, ncols)``.
        cmap : str, Colormap, or None, optional
            Colormap mapping surface height ``Z`` to vertex colors.
        colormap : str, Colormap, or None, optional
            Long alias for ``cmap`` specifying the colormap.
        vmin : float or None, optional
            Lower height bound for color normalization.
        vmax : float or None, optional
            Upper height bound for color normalization.
        norm : Normalize, str, or None, optional
            Color normalizer instance or name applied to ``Z``.
        wireframe : bool, default False
            If ``True``, overlay subtle 3D mesh wireframe grid lines.
        alpha : float, default 1.0
            Surface opacity in ``[0, 1]``.
        label : str or None, optional
            Optional legend label for the 3D surface.
        facecolors : 3D array-like of shape ``(nrows, ncols, 3|4)`` or None, optional
            Explicit per-cell/vertex RGB or RGBA color array draped directly
            onto the surface mesh.
        shade : bool, str, or None, optional
            Enable relief hillshading on the surface (``True``, ``'swiss'``, or
            ``'horn'`` delegates to :meth:`drape_terrain`).
        lightsource : LightSource or None, optional
            Preconfigured :class:`~plotato.terrain.LightSource` instance
            controlling hillshade illumination.
        azdeg : float, default 315.0
            Primary illumination azimuth in degrees clockwise from north when
            shading is active.
        altdeg : float, default 45.0
            Primary illumination altitude angle above the horizon in degrees.
        multidirectional : bool, default True
            Use Swiss multi-directional shading when ``shade`` is active.
        vert_exag : float, default 1.0
            Vertical exaggeration factor for hillshade gradient computation.
        blend_mode : {'hsv', 'overlay', 'soft', 'multiply'}, default 'soft'
            Blending mode combining hillshade illumination with surface colors.
        fraction : float, default 1.0
            Shading contrast intensity multiplier.
        colorbar : bool, str, or None, default False
            If truthy (or location string like ``'r'``), attach a colorbar for
            the surface height colormap.
        colorbar_kw : dict of str to Any or None, optional
            Extra keyword arguments forwarded to ``self.colorbar()``.

        Returns
        -------
        Mappable
            Color-mapped surface handle usable with ``colorbar(...)``.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> x = np.linspace(-3.0, 3.0, 36)
        >>> y = np.linspace(-3.0, 3.0, 36)
        >>> X, Y = np.meshgrid(x, y)
        >>> Z = np.sin(np.hypot(X, Y)) / np.maximum(0.4, np.hypot(X, Y))
        >>> fig, ax = plt.subplots(proj="3d", refwidth=4.2, refheight=3.6)
        >>> ax.plot_surface(X, Y, Z, cmap="viridis", wireframe=False, colorbar="r",
        ...                 colorbar_kw={"label": "Amplitude ($z$)"})
        >>> ax.view_init(elev=28.0, azim=-45.0)
        >>> fig.save("plot_surface_sinc.svg")
        """
        self._is_3d = True
        z_arr = np.asarray(Z, dtype=np.float64)
        raw_cmap = cmap if cmap is not None else colormap

        # Shaded relief color draping when `lightsource` is given or `shade` requests hillshading.
        want_hillshade = lightsource is not None or (
            isinstance(shade, str)
            and shade.strip().lower() in ("hillshade", "swiss", "relief", "terrain")
        )
        if facecolors is None and want_hillshade:
            use_multi = multidirectional
            if isinstance(shade, str) and shade.strip().lower() == "swiss":
                use_multi = True
            return self.drape_terrain(
                X,
                Y,
                z_arr,
                cmap=raw_cmap if raw_cmap is not None else "topo_hypsometric",
                azdeg=azdeg,
                altdeg=altdeg,
                multidirectional=use_multi,
                lightsource=lightsource,
                vert_exag=vert_exag,
                blend_mode=blend_mode,
                fraction=fraction,
                vmin=vmin,
                vmax=vmax,
                norm=norm,
                wireframe=wireframe,
                alpha=alpha,
                colorbar=colorbar,
                colorbar_kw=colorbar_kw,
                label=label,
            )

        vertex_colors_flat: np.ndarray | None = None
        if facecolors is not None:
            fc = np.asarray(facecolors)
            nrows, ncols = z_arr.shape
            if fc.ndim == 3 and fc.shape[2] in (3, 4):
                fc_f = (
                    fc.astype(np.float64) / 255.0
                    if fc.dtype == np.uint8
                    else fc.astype(np.float64, copy=False)
                )
                if fc_f.shape[:2] == (nrows, ncols):
                    rgba = np.ones((nrows, ncols, 4), dtype=np.float64)
                    rgba[:, :, : fc_f.shape[2]] = np.clip(fc_f, 0.0, 1.0)
                    vertex_colors_flat = rgba.reshape(nrows * ncols, 4)
                elif fc_f.shape[:2] == (nrows - 1, ncols - 1):
                    # Smoothly average per-quad facecolors to grid vertices.
                    acc = np.zeros((nrows, ncols, 4), dtype=np.float64)
                    cnt = np.zeros((nrows, ncols, 1), dtype=np.float64)
                    pad = np.ones((nrows - 1, ncols - 1, 4), dtype=np.float64)
                    pad[:, :, : fc_f.shape[2]] = np.clip(fc_f, 0.0, 1.0)
                    acc[:-1, :-1] += pad
                    acc[:-1, 1:] += pad
                    acc[1:, :-1] += pad
                    acc[1:, 1:] += pad
                    cnt[:-1, :-1] += 1.0
                    cnt[:-1, 1:] += 1.0
                    cnt[1:, :-1] += 1.0
                    cnt[1:, 1:] += 1.0
                    vertex_colors_flat = (acc / np.maximum(cnt, 1.0)).reshape(
                        nrows * ncols, 4
                    )
                else:
                    raise ValueError(
                        f"facecolors spatial shape {fc.shape[:2]} incompatible with Z shape {z_arr.shape}"
                    )
            elif (
                fc.ndim == 2 and fc.shape[0] == nrows * ncols and fc.shape[1] in (3, 4)
            ):
                fc_f = (
                    fc.astype(np.float64) / 255.0
                    if fc.dtype == np.uint8
                    else fc.astype(np.float64, copy=False)
                )
                rgba = np.ones((nrows * ncols, 4), dtype=np.float64)
                rgba[:, : fc_f.shape[1]] = np.clip(fc_f, 0.0, 1.0)
                vertex_colors_flat = rgba
            else:
                raise ValueError(
                    f"facecolors shape {fc.shape} incompatible with Z shape {z_arr.shape}"
                )

        if norm is not None:
            self._handle.format_axes(self._id, color_norm=_unwrap_plotato_spec(norm))
            if vmin is None and getattr(norm, "vmin", None) is not None:
                vmin = float(norm.vmin)
            if vmax is None and getattr(norm, "vmax", None) is not None:
                vmax = float(norm.vmax)

        resolved_cmap = self._register_cmap(raw_cmap) if raw_cmap is not None else None
        mappable = self._record_mappable(z_arr, resolved_cmap, vmin, vmax)
        if norm is not None:
            mappable.norm = norm
        self._handle.add_surface3d(
            self._id,
            X,
            Y,
            z_arr,
            colormap=mappable.colormap,
            vmin=mappable.vmin,
            vmax=mappable.vmax,
            wireframe=bool(wireframe),
            alpha=float(alpha),
            label=label,
            vertex_colors=vertex_colors_flat,
        )
        self._maybe_add_guides(
            mappable,
            colorbar=colorbar,
            colorbar_kw=colorbar_kw,
        )
        return mappable

    def drape_terrain(
        self,
        X: Any,
        Y: Any,
        Z: Any,
        *,
        cmap: Any = "topo_hypsometric",
        azdeg: float = 315.0,
        altdeg: float = 45.0,
        multidirectional: bool = True,
        lights: Sequence[Sequence[float]] | None = None,
        lightsource: Any = None,
        vert_exag: float = 1.0,
        dx: float | None = None,
        dy: float | None = None,
        blend_mode: str = "soft",
        fraction: float = 1.0,
        vmin: float | None = None,
        vmax: float | None = None,
        norm: Any = None,
        wireframe: bool = False,
        alpha: float = 1.0,
        colorbar: Any = False,
        colorbar_kw: dict[str, Any] | None = None,
        label: str | None = None,
    ) -> Mappable:
        r"""Render a 3D elevation surface mesh draped with pure-Rust hillshaded hypsometric relief.

        Combines Horn (1981) or Swiss multi-directional shaded relief with
        split land/ocean hypsometric coloring anchored at sea level (``0 m``),
        draped cleanly onto Plotato's 3D surface mesh across SVG, PDF, CPU PNG,
        and WGPU outputs.

        Parameters
        ----------
        X : 1D or 2D array-like
            Horizontal x-coordinates matching ``Z.shape`` (or 1D vector of
            length ``ncols``).
        Y : 1D or 2D array-like
            Horizontal y-coordinates matching ``Z.shape`` (or 1D vector of
            length ``nrows``).
        Z : 2D array-like
            Elevation or bathymetry array of shape ``(nrows, ncols)`` in meters.
        cmap : str, Colormap, or None, default 'topo_hypsometric'
            Colormap draped onto the terrain surface (pass ``None`` for
            monochrome shaded relief).
        azdeg : float, default 315.0
            Primary illumination azimuth angle in degrees clockwise from north.
        altdeg : float, default 45.0
            Primary illumination altitude angle above the horizon in degrees.
        multidirectional : bool, default True
            Use Swiss-style multi-directional shaded relief (``False`` uses
            single-source Horn shading).
        lights : sequence of sequence of float or None, optional
            Explicit weighted directional lights ``[(azdeg, altdeg, weight), ...]``.
        lightsource : LightSource or None, optional
            Preconfigured :class:`~plotato.terrain.LightSource` instance.
        vert_exag : float, default 1.0
            Vertical exaggeration multiplier for terrain slope computation.
        dx : float or None, optional
            Explicit horizontal grid spacing override along x (auto-inferred
            from ``X`` when ``None``).
        dy : float or None, optional
            Explicit horizontal grid spacing override along y (auto-inferred
            from ``Y`` when ``None``).
        blend_mode : {'hsv', 'overlay', 'soft', 'multiply'}, default 'soft'
            Blend mode combining hillshade illumination with hypsometric colors.
        fraction : float, default 1.0
            Shading contrast intensity in ``[0, inf)``.
        vmin : float or None, optional
            Explicit lower elevation limit for color normalization.
        vmax : float or None, optional
            Explicit upper elevation limit for color normalization.
        norm : Normalize, str, dict, or None, optional
            Explicit color normalizer (defaults to ``SeaLevelNorm(0.0)`` for
            split hypsometric colormaps spanning sea level ``0 m``).
        wireframe : bool, default False
            Overlay subtle 3D wireframe mesh lines on top of the draped relief.
        alpha : float, default 1.0
            Surface opacity in ``[0, 1]``.
        colorbar : bool, str, or None, default False
            If truthy (or location string like ``'r'``), attach a colorbar
            synced with the terrain colormap and sea-level norm.
        colorbar_kw : dict of str to Any or None, optional
            Extra keyword arguments forwarded to ``self.colorbar()``.
        label : str or None, optional
            Optional series label.

        Returns
        -------
        Mappable
            Color-mapped handle usable with ``ax.colorbar(m)`` or
            ``fig.colorbar(m)``.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> x = np.linspace(-4.0, 4.0, 40)
        >>> y = np.linspace(-4.0, 4.0, 40)
        >>> X, Y = np.meshgrid(x, y)
        >>> Z = 1800.0 * np.exp(-0.22 * ((X - 0.6) ** 2 + (Y + 0.4) ** 2)) - 400.0
        >>> fig, ax = plt.subplots(proj="3d", refwidth=4.2, refheight=3.6)
        >>> m = ax.drape_terrain(X, Y, Z, cmap="topo_hypsometric", vert_exag=1.5, colorbar="r",
        ...                      colorbar_kw={"label": "Elevation ($z$, m)"})
        >>> ax.view_init(elev=30.0, azim=-50.0)
        >>> fig.save("drape_terrain_peak.svg")
        """
        from .norms import SeaLevelNorm
        from .terrain import _coerce_lights

        self._is_3d = True
        z_arr = np.ascontiguousarray(Z, dtype=np.float64)

        eff_az = float(azdeg)
        eff_alt = float(altdeg)
        eff_multi = bool(multidirectional)
        eff_lights = _coerce_lights(lights)
        hsv_min_val, hsv_max_val, hsv_min_sat, hsv_max_sat = 0.0, 1.0, 1.0, 0.0
        if lightsource is not None:
            eff_az = float(getattr(lightsource, "azdeg", eff_az))
            eff_alt = float(getattr(lightsource, "altdeg", eff_alt))
            eff_multi = bool(getattr(lightsource, "multidirectional", eff_multi))
            ls_lights = getattr(lightsource, "lights", None)
            eff_lights = _coerce_lights(ls_lights) if ls_lights is not None else None
            hsv_min_val = float(getattr(lightsource, "hsv_min_val", 0.0))
            hsv_max_val = float(getattr(lightsource, "hsv_max_val", 1.0))
            hsv_min_sat = float(getattr(lightsource, "hsv_min_sat", 1.0))
            hsv_max_sat = float(getattr(lightsource, "hsv_max_sat", 0.0))

        eff_cmap: str | None
        if cmap is None or (isinstance(cmap, str) and not cmap.strip()):
            eff_cmap = None
        else:
            eff_cmap = self._register_cmap(cmap)

        eff_norm = norm
        norm_spec = (
            eff_norm.to_plotato_spec()
            if eff_norm is not None and hasattr(eff_norm, "to_plotato_spec")
            else eff_norm
        )
        eff_vmin = vmin
        eff_vmax = vmax
        if eff_norm is not None:
            if eff_vmin is None and getattr(eff_norm, "vmin", None) is not None:
                eff_vmin = float(eff_norm.vmin)
            if eff_vmax is None and getattr(eff_norm, "vmax", None) is not None:
                eff_vmax = float(eff_norm.vmax)

        lo, hi = self._handle.add_drape_terrain(
            self._id,
            X,
            Y,
            z_arr,
            colormap=eff_cmap,
            vmin=eff_vmin,
            vmax=eff_vmax,
            color_norm=norm_spec,
            azdeg=eff_az,
            altdeg=eff_alt,
            multidirectional=eff_multi,
            lights=eff_lights,
            blend_mode=str(blend_mode),
            vert_exag=float(vert_exag),
            dx=float(dx) if dx is not None else None,
            dy=float(dy) if dy is not None else None,
            fraction=float(fraction),
            wireframe=bool(wireframe),
            alpha=float(alpha),
            label=label,
            hsv_min_val=hsv_min_val,
            hsv_max_val=hsv_max_val,
            hsv_min_sat=hsv_min_sat,
            hsv_max_sat=hsv_max_sat,
        )

        mappable_norm = eff_norm
        if (
            mappable_norm is None
            and eff_cmap is not None
            and eff_cmap.lower().rstrip("_rs")
            in {"topo_hypsometric", "swiss_relief", "ocean_bathy", "etopo_editorial"}
            and lo < 0.0
            and hi > 0.0
        ):
            mappable_norm = SeaLevelNorm(0.0, vmin=float(lo), vmax=float(hi))

        mappable = Mappable(
            eff_cmap if eff_cmap is not None else "Greys",
            float(lo),
            float(hi),
            self._id,
            norm=mappable_norm,
        )
        self._last_mappable = mappable
        self._maybe_add_guides(
            mappable,
            colorbar=colorbar,
            colorbar_kw=colorbar_kw,
        )
        return mappable

    def scatter3d(
        self,
        x: Any,
        y: Any,
        z: Any,
        *,
        s: Any = None,
        c: Any = None,
        color: str | None = None,
        cmap: str | None = None,
        colormap: str | None = None,
        vmin: float | None = None,
        vmax: float | None = None,
        alpha: float = 1.0,
        label: str | None = None,
    ) -> Mappable | Axes:
        r"""Plot 3D scatter markers in Cartesian ``(x, y, z)`` space.

        Projects and depth-sorts 3D points with optional per-point marker sizes
        ``s`` and scalar colormap encoding ``c`` through ``cmap``.

        Parameters
        ----------
        x : 1D array-like
            X-coordinates of the 3D points (length ``N``).
        y : 1D array-like
            Y-coordinates of the 3D points matching ``x``.
        z : 1D array-like
            Z-coordinates of the 3D points matching ``x``.
        s : float, 1D array-like, or None, optional
            Marker area(s) in points squared (scalar or per-point array).
        c : 1D array-like of float, str, or None, optional
            Per-point scalar values mapped through ``cmap``, or uniform color
            string.
        color : str or None, optional
            Uniform marker color when ``c`` is not color-mapped.
        cmap : str or None, optional
            Colormap name mapping numeric ``c`` values to marker colors.
        colormap : str or None, optional
            Long alias for ``cmap``.
        vmin : float or None, optional
            Lower normalization bound for numeric ``c``.
        vmax : float or None, optional
            Upper normalization bound for numeric ``c``.
        alpha : float, default 1.0
            Marker opacity in ``[0, 1]``.
        label : str or None, optional
            Legend label for the 3D scatter series.

        Returns
        -------
        Mappable or Axes
            :class:`~plotato.axes.Mappable` when color-mapped via numeric ``c``,
            otherwise this :class:`~plotato.axes.Axes`.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> rng = np.random.default_rng(7)
        >>> t = np.linspace(0.0, 4.0 * np.pi, 80)
        >>> x = np.cos(t) + 0.08 * rng.normal(size=t.size)
        >>> y = np.sin(t) + 0.08 * rng.normal(size=t.size)
        >>> z = 0.25 * t
        >>> fig, ax = plt.subplots(proj="3d", refwidth=4.0, refheight=3.6)
        >>> ax.scatter3d(x, y, z, s=30.0, c=z, cmap="viridis")
        >>> ax.view_init(elev=24.0, azim=-40.0)
        >>> fig.save("scatter3d_helix.svg")
        """
        self._is_3d = True
        c_values = None
        resolved_color = color
        if c is not None:
            if isinstance(c, str):
                resolved_color = c
            else:
                c_values = np.asarray(c, dtype=np.float64)

        mappable: Mappable | None = None
        if c_values is not None:
            mappable = self._record_mappable(c_values, cmap or colormap, vmin, vmax)
            use_cmap: str | None = mappable.colormap
            use_vmin = mappable.vmin
            use_vmax = mappable.vmax
        else:
            use_cmap = cmap or colormap
            use_vmin = vmin
            use_vmax = vmax

        self._handle.add_scatter3d(
            self._id,
            x,
            y,
            z,
            sizes=s,
            color=resolved_color,
            c_values=c_values,
            colormap=use_cmap,
            vmin=use_vmin,
            vmax=use_vmax,
            alpha=float(alpha),
            label=label,
        )
        return mappable if mappable is not None else self

    def plot3d(
        self,
        x: Any,
        y: Any,
        z: Any,
        *,
        color: str | None = None,
        c: str | None = None,
        linewidth: float | None = None,
        lw: float | None = None,
        alpha: float = 1.0,
        label: str | None = None,
    ) -> Axes:
        r"""Plot a 3D continuous polyline through ``(x, y, z)`` coordinates.

        Marks the axes as 3D and renders a projected curve in the 3D camera
        frame with configurable color, width, and opacity.

        Parameters
        ----------
        x : 1D array-like
            X-coordinates along the 3D curve (length ``N``).
        y : 1D array-like
            Y-coordinates along the 3D curve matching ``x``.
        z : 1D array-like
            Z-coordinates along the 3D curve matching ``x``.
        color : str or None, optional
            Line stroke color string.
        c : str or None, optional
            Short alias for ``color``.
        linewidth : float or None, optional
            Line stroke width in points.
        lw : float or None, optional
            Short alias for ``linewidth`` in points.
        alpha : float, default 1.0
            Line opacity in ``[0, 1]``.
        label : str or None, optional
            Legend label for the 3D curve.

        Returns
        -------
        Axes
            This axes for chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> t = np.linspace(0.0, 6.0 * np.pi, 240)
        >>> x = np.cos(t) * (1.0 + 0.25 * np.cos(5.0 * t))
        >>> y = np.sin(t) * (1.0 + 0.25 * np.cos(5.0 * t))
        >>> z = 0.25 * np.sin(5.0 * t)
        >>> fig, ax = plt.subplots(proj="3d", refwidth=4.0, refheight=3.6)
        >>> ax.plot3d(x, y, z, color="#0f766e", linewidth=2.0, label="Torus knot")
        >>> ax.view_init(elev=26.0, azim=-35.0)
        >>> fig.save("plot3d_torus_knot.svg")
        """
        self._is_3d = True
        self._handle.add_line3d(
            self._id,
            x,
            y,
            z,
            color=color if color is not None else c,
            linewidth=linewidth if linewidth is not None else lw,
            alpha=float(alpha),
            label=label,
        )
        return self

    line3d = plot3d

    def plot_trisurf(
        self,
        vertices: Any,
        indices: Any = None,
        *,
        z: Any = None,
        triangles: Any = None,
        vertex_colors: Any = None,
        color: str | None = None,
        face_color: str | None = None,
        alpha: float = 1.0,
        label: str | None = None,
    ) -> Axes:
        r"""Plot a 3D triangle mesh surface from vertices and triangle indices.

        Supports either ``plot_trisurf(vertices, indices)`` where ``vertices``
        has shape ``(N, 3)`` and ``indices`` has shape ``(T, 3)``, or
        ``plot_trisurf(x, y, z=z, triangles=tris)`` with separate 1D coordinate
        arrays.

        Parameters
        ----------
        vertices : 2D array-like of shape ``(N, 3)`` or 1D x-array
            Either an ``(N, 3)`` array of ``(x, y, z)`` vertex coordinates, or
            a 1D array of x-coordinates when ``z`` is supplied.
        indices : 2D array-like of int of shape ``(T, 3)`` or 1D y-array, optional
            Triangle vertex index triplets when ``vertices`` is ``(N, 3)``, or
            a 1D array of y-coordinates when ``z`` is provided.
        z : 1D array-like or None, optional
            1D z-coordinates pairing with 1D ``vertices`` (x) and ``indices`` (y).
        triangles : 2D array-like of int of shape ``(T, 3)`` or None, optional
            Explicit triangle vertex index triplets when passing ``x, y, z``.
        vertex_colors : 2D array-like of shape ``(N, 3|4)`` or None, optional
            Optional per-vertex RGB/RGBA float colors in ``[0, 1]``.
        color : str or None, optional
            Uniform face color string when ``vertex_colors`` is not provided.
        face_color : str or None, optional
            Alias for ``color`` specifying the uniform mesh face color.
        alpha : float, default 1.0
            Surface opacity in ``[0, 1]``.
        label : str or None, optional
            Optional legend label for the 3D triangle mesh.

        Returns
        -------
        Axes
            This axes for chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> verts = np.array([
        ...     [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0],
        ...     [0.0, -1.0, 0.0], [0.0, 0.0, 1.2],
        ... ])
        >>> tris = np.array([[4, 0, 1], [4, 1, 2], [4, 2, 3], [4, 3, 0]])
        >>> fig, ax = plt.subplots(proj="3d", refwidth=3.8, refheight=3.4)
        >>> ax.plot_trisurf(verts, tris, color="#0f766e", alpha=0.88)
        >>> ax.view_init(elev=25.0, azim=-40.0)
        >>> fig.save("plot_trisurf_pyramid.svg")
        """
        self._is_3d = True
        if z is not None and triangles is not None:
            x_arr = np.asarray(vertices, dtype=np.float64)
            y_arr = np.asarray(indices, dtype=np.float64)
            z_arr = np.asarray(z, dtype=np.float64)
            verts = np.column_stack([x_arr, y_arr, z_arr])
            tris = triangles
        else:
            verts = vertices
            tris = triangles if triangles is not None else indices
            if tris is None:
                raise ValueError("plot_trisurf/mesh3d requires triangle indices")

        self._handle.add_mesh3d(
            self._id,
            verts,
            tris,
            vertex_colors=vertex_colors,
            face_color=face_color if face_color is not None else color,
            alpha=float(alpha),
            label=label,
        )
        return self

    mesh3d = plot_trisurf

    def bar3d(
        self,
        x: Any,
        y: Any,
        z: Any,
        dx: Any,
        dy: Any,
        dz: Any,
        **kwargs: Any,
    ) -> Any:
        r"""Render 3D rectangular prism bars using the native 3D mesh Z-buffer.

        Convenience method delegating to :func:`plotato.plot3d.bar3d`.

        Parameters
        ----------
        x : 1D array-like
            Base corner x-coordinates for each 3D bar.
        y : 1D array-like
            Base corner y-coordinates matching ``x``.
        z : float or 1D array-like
            Base z-elevation(s) from which each 3D bar rises.
        dx : float or 1D array-like
            Scalar or per-bar width(s) along the x-axis matching ``x`` and ``y``.
        dy : float or 1D array-like
            Scalar or per-bar depth(s) along the y-axis matching ``x`` and ``y``.
        dz : 1D array-like
            Bar height(s) along the z-axis matching ``x`` and ``y``.
        **kwargs : Any
            Additional styling options forwarded to
            :func:`plotato.plot3d.bar3d`, including ``color``, ``cmap``,
            ``shade``, ``alpha``, and ``label``.

        Returns
        -------
        Axes or Mappable
            Handle returned by :func:`plotato.plot3d.bar3d`.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> gx, gy = np.meshgrid(np.arange(4, dtype=float), np.arange(4, dtype=float))
        >>> x, y = gx.ravel(), gy.ravel()
        >>> dz = 1.0 + 0.6 * x + 0.4 * y
        >>> fig, ax = plt.subplots(proj="3d", refwidth=4.0, refheight=3.6)
        >>> ax.bar3d(x, y, np.zeros_like(dz), 0.7, 0.7, dz, cmap="viridis")
        >>> ax.view_init(elev=28.0, azim=-45.0)
        >>> fig.save("ax_bar3d_grid.svg")
        """
        from . import plot3d as _plot3d

        return _plot3d.bar3d(self, x, y, z, dx, dy, dz, **kwargs)

    def quiver3d(
        self,
        X: Any,
        Y: Any,
        Z: Any,
        U: Any,
        V: Any,
        W: Any,
        **kwargs: Any,
    ) -> Any:
        r"""Render 3D vector arrows with shafts and arrowheads in ``(X, Y, Z)`` space.

        Convenience method delegating to :func:`plotato.plot3d.quiver3d`.

        Parameters
        ----------
        X : array-like
            Arrow tail x-coordinates (1D or 3D grid).
        Y : array-like
            Arrow tail y-coordinates matching ``X``.
        Z : array-like
            Arrow tail z-coordinates matching ``X``.
        U : array-like
            X-component of each 3D vector matching ``X``.
        V : array-like
            Y-component of each 3D vector matching ``X``.
        W : array-like
            Z-component of each 3D vector matching ``X``.
        **kwargs : Any
            Options forwarded to :func:`plotato.plot3d.quiver3d`, including
            ``length``, ``normalize``, ``arrow_length_ratio``, ``color``,
            ``cmap``, ``linewidth``, and ``alpha``.

        Returns
        -------
        Axes or Mappable
            Handle returned by :func:`plotato.plot3d.quiver3d`.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> g = np.linspace(-1.0, 1.0, 3)
        >>> X, Y, Z = np.meshgrid(g, g, g)
        >>> U, V, W = -Y, X, 0.4 * np.ones_like(Z)
        >>> fig, ax = plt.subplots(proj="3d", refwidth=4.0, refheight=3.6)
        >>> ax.quiver3d(X, Y, Z, U, V, W, length=0.45, normalize=True, color="#1d4ed8")
        >>> ax.view_init(elev=24.0, azim=-40.0)
        >>> fig.save("ax_quiver3d_curl.svg")
        """
        from . import plot3d as _plot3d

        return _plot3d.quiver3d(self, X, Y, Z, U, V, W, **kwargs)

    def contour3d(
        self,
        X: Any,
        Y: Any,
        Z: Any,
        **kwargs: Any,
    ) -> Any:
        r"""Render 3D contour isolines with optional wall projection via ``zdir``/``offset``.

        Convenience method delegating to :func:`plotato.plot3d.contour3d`.

        Parameters
        ----------
        X : 1D or 2D array-like
            Horizontal grid x-coordinates matching ``Z.shape``.
        Y : 1D or 2D array-like
            Horizontal grid y-coordinates matching ``Z.shape``.
        Z : 2D array-like
            2D scalar height/field matrix of shape ``(nrows, ncols)``.
        **kwargs : Any
            Options forwarded to :func:`plotato.plot3d.contour3d`, including
            ``levels``, ``zdir``, ``offset``, ``cmap``, ``color``,
            ``linewidth``, and ``alpha``.

        Returns
        -------
        Mappable or Axes
            Handle returned by :func:`plotato.plot3d.contour3d`.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> x = np.linspace(-2.5, 2.5, 32)
        >>> y = np.linspace(-2.5, 2.5, 32)
        >>> X, Y = np.meshgrid(x, y)
        >>> Z = np.exp(-0.35 * (X ** 2 + Y ** 2))
        >>> fig, ax = plt.subplots(proj="3d", refwidth=4.0, refheight=3.6)
        >>> ax.contour3d(X, Y, Z, levels=8, cmap="viridis")
        >>> ax.view_init(elev=28.0, azim=-45.0)
        >>> fig.save("ax_contour3d_hill.svg")
        """
        from . import plot3d as _plot3d

        return _plot3d.contour3d(self, X, Y, Z, **kwargs)

    def voxels(
        self,
        filled: Any,
        **kwargs: Any,
    ) -> Any:
        r"""Render exposed exterior faces of a 3D boolean voxel occupancy grid.

        Convenience method delegating to :func:`plotato.plot3d.voxels`.

        Parameters
        ----------
        filled : 3D array-like of bool
            Boolean occupancy array of shape ``(nx, ny, nz)`` where ``True``
            marks occupied voxel cells.
        **kwargs : Any
            Options forwarded to :func:`plotato.plot3d.voxels`, including
            ``facecolors``, ``edgecolor``, ``alpha``, and ``shade``.

        Returns
        -------
        Axes
            Handle returned by :func:`plotato.plot3d.voxels`.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> ix, iy, iz = np.indices((5, 5, 5))
        >>> filled = ((ix - 2) ** 2 + (iy - 2) ** 2 + (iz - 2) ** 2) <= 4
        >>> fig, ax = plt.subplots(proj="3d", refwidth=3.8, refheight=3.6)
        >>> ax.voxels(filled, facecolors="#0f766e", alpha=0.88)
        >>> ax.view_init(elev=25.0, azim=-40.0)
        >>> fig.save("ax_voxels_sphere.svg")
        """
        from . import plot3d as _plot3d

        return _plot3d.voxels(self, filled, **kwargs)

    def view_init(
        self,
        elev: float | None = None,
        azim: float | None = None,
        *,
        distance: float | None = None,
        fov: float | None = None,
        orthographic: bool | None = None,
    ) -> Axes:
        r"""Configure the 3D camera elevation, azimuth, distance, FOV, and projection mode.

        Updates the active 3D perspective or orthographic camera parameters for
        this axes.

        Parameters
        ----------
        elev : float or None, optional
            Camera elevation angle above the x-y plane in degrees (e.g. ``25.0``).
        azim : float or None, optional
            Camera azimuth angle around the z-axis in degrees (e.g. ``-45.0``).
        distance : float or None, optional
            Camera distance from the scene center in normalized scene units.
        fov : float or None, optional
            Vertical field of view in degrees for perspective projection.
        orthographic : bool or None, optional
            If ``True``, switch to orthographic projection; if ``False``, use
            perspective projection.

        Returns
        -------
        Axes
            This axes for chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> t = np.linspace(0.0, 4.0 * np.pi, 120)
        >>> fig, ax = plt.subplots(proj="3d", refwidth=3.8, refheight=3.4)
        >>> ax.plot3d(np.cos(t), np.sin(t), 0.2 * t, color="#1d4ed8", linewidth=2.0)
        >>> ax.view_init(elev=32.0, azim=-60.0, fov=35.0, orthographic=False)
        >>> fig.save("ax_view_init_camera.svg")
        """
        self._is_3d = True
        self._handle.set_camera3d(
            self._id,
            elev=elev,
            azim=azim,
            distance=distance,
            fov=fov,
            orthographic=orthographic,
        )
        return self
