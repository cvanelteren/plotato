"""Datashader-style point/line rasterization method (`datashade`) for Plotato Axes."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any
from ._typing import ArrayLike, ColormapLike, GuidePlacement, NormLike
import numpy as np
from ._axes_helpers import (
    Mappable,
)
from .colors import Cycle, parse_color_rgba
from .rc import rc
from .scales import Norm as _resolve_norm

if TYPE_CHECKING:
    pass


if TYPE_CHECKING:
    from ._typing_protocols import _AxesMixinHost as _MixinBase
else:
    _MixinBase = object


class _Axes2DDatashadeMixin(_MixinBase):
    """Datashader-style point/line rasterization method (`datashade`) for Plotato Axes."""

    def datashade(
        self,
        x: ArrayLike,
        y: ArrayLike,
        *,
        values: ArrayLike | None = None,
        categories: Any = None,
        color_key: Any = None,
        kind: str = "points",
        agg: str = "count",
        how: str | None = None,
        cmap: ColormapLike = "viridis",
        nx: int | None = None,
        ny: int | None = None,
        bins: int | tuple[int, int] | None = None,
        resolution: int | tuple[int, int] | None = None,
        xlim: tuple[float, float] | None = None,
        ylim: tuple[float, float] | None = None,
        vmin: float | None = None,
        vmax: float | None = None,
        norm: NormLike | None = None,
        spread: int = 0,
        dynspread: bool = False,
        alpha: float = 1.0,
        min_alpha: float = 0.15,
        colorbar: GuidePlacement | None = None,
        colorbar_kw: Mapping[str, object] | None = None,
        legend: GuidePlacement | None = None,
        legend_kw: Mapping[str, object] | None = None,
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

        def _prep_1d(arr: ArrayLike) -> Any:
            if isinstance(arr, np.ndarray):
                if arr.ndim == 1:
                    return arr
                return arr.ravel()
            return np.asarray(arr, dtype=np.float64).ravel()

        def _resolve_res(
            nx_v: int | None,
            ny_v: int | None,
            bins_v: object,
            res_v: object,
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
