"""Quiver vector field and datashade refresh helpers for Plotato Axes."""

from __future__ import annotations

import math
from typing import Any, TYPE_CHECKING, cast
from ._typing import (
    ColorLike,
    ColorSequence,
    ColormapLike,
    GuidePlacement,
    LevelsLike,
    NormLike,
)
import numpy as np
from ._axes_helpers import (
    Mappable,
)
from .colors import Colormap, _lookup_custom_cmap
from .scales import Norm as _resolve_norm

if TYPE_CHECKING:
    from .axes import Axes


if TYPE_CHECKING:
    from ._typing_protocols import _AxesMixinHost as _MixinBase
else:
    _MixinBase = object


class _Axes2DQuiverMixin(_MixinBase):
    """Quiver vector field and datashade refresh helpers for Plotato Axes."""

    def quiver(
        self,
        *args: object,
        color: str | None = None,
        c: ColorLike | ColorSequence | None = None,
        cmap: ColormapLike | None = None,
        colormap: ColormapLike | None = None,
        cmap_kw: dict[str, Any] | None = None,
        norm: NormLike | None = None,
        norm_kw: dict[str, Any] | None = None,
        levels: LevelsLike | None = None,
        values: LevelsLike | None = None,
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
        colorbar: GuidePlacement | None = None,
        colorbar_kw: dict[str, object] | None = None,
        legend: GuidePlacement | None = None,
        legend_kw: dict[str, object] | None = None,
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
        c_arr = None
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
        return cast("Axes", self)

    @staticmethod
    def _resolve_datashade_mappable_style(
        eff_norm: object,
        eff_how: str,
        base_cmap: str,
        rust_cmap: str,
        cbar_log_scale: bool,
    ) -> tuple[str, object]:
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
